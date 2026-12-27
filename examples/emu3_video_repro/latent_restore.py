"""接收端部分视觉 Token 零训练恢复器（对比 R1 锚点直接填补 vs R3 4D 潜空间局部插值补全）。

技术边界说明：
- 本模块不重新训练任何神经网络权重，完全复用官方预训练 BAAI/Emu3-VisionTokenizer。
- R1（ID 级锚点填补）：未收到细节的位置直接复制同块强保护锚点 ID，再调用标准 model.decode()。
- R3（4D 码本潜空间插值补全）：把已到达的锚点与细节 Token 映射到 4 维码本嵌入向量，
  对缺失位置使用局部高斯加权近邻（k-NN）插值补全潜向量，再直接走 post_quant_conv + decoder。
  当 100% Token 均到达时，R3 与标准 model.decode() 在数学上逐像素等价。
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .spatial_tiling import TileLayout
from .video_codec import Emu3VideoCodec
from .video_packet import MODE_CLIP_3D_INDEP, MODE_FRAME_2D


def build_partial_state(
    layout: TileLayout,
    anchors: list[int],
    received_details: dict[int, list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """根据接收端已收到的锚点与部分细节块，组装 (token_grid, known_mask)。"""
    if len(anchors) != layout.num_groups:
        raise ValueError(f"锚点数量 {len(anchors)} 与分块数 {layout.num_groups} 不一致")
    grid = np.full((layout.rows, layout.cols), -1, dtype=np.int64)
    known = np.zeros((layout.rows, layout.cols), dtype=bool)

    for tile in layout.tiles:
        ar, ac = tile.anchor_pos
        grid[ar, ac] = int(anchors[tile.group_id])
        known[ar, ac] = True
        if tile.group_id in received_details:
            vals = received_details[tile.group_id]
            if len(vals) != len(tile.detail_positions):
                raise ValueError(
                    f"块 {tile.group_id} 细节 Token 数 {len(vals)} 与布局 {len(tile.detail_positions)} 不一致"
                )
            for (r, c), tok in zip(tile.detail_positions, vals):
                grid[r, c] = int(tok)
                known[r, c] = True
    return grid, known


def complete_grid_r1_anchor_fill(
    layout: TileLayout,
    anchors: list[int],
    received_details: dict[int, list[int]],
) -> list[list[int]]:
    """恢复策略 R1：缺失位置直接复制所属空间块的强保护锚点 ID。"""
    grid, known = build_partial_state(layout, anchors, received_details)
    for tile in layout.tiles:
        if tile.group_id not in received_details:
            anchor_tok = int(anchors[tile.group_id])
            for r, c in tile.detail_positions:
                grid[r, c] = anchor_tok
                known[r, c] = True
    assert bool(np.all(known)), "R1 填补后不应存在未填充位置"
    return grid.tolist()


def interpolate_latent_r3(
    layout: TileLayout,
    anchors: list[int],
    received_details: dict[int, list[int]],
    embedding_table: np.ndarray,
    k_neighbors: int = 8,
    sigma: float = 2.2,
) -> np.ndarray:
    """恢复策略 R3：在 4D 码本潜空间对缺失格子做局部 k-NN 高斯加权插值，已到达格子原封不动保留。"""
    grid, known = build_partial_state(layout, anchors, received_details)
    emb = np.asarray(embedding_table, dtype=np.float32)  # (V, D)
    dim = emb.shape[1]

    latent = np.zeros((layout.rows, layout.cols, dim), dtype=np.float32)
    known_rc = np.argwhere(known)  # (N_known, 2)
    known_ids = grid[known]
    known_vecs = emb[known_ids]  # (N_known, D)
    latent[known] = known_vecs

    missing_rc = np.argwhere(~known)
    if missing_rc.shape[0] == 0:
        return latent  # 100% 到达时原样返回，零误差

    # 向量化距离矩阵: (N_miss, N_known)
    diff = missing_rc[:, None, :].astype(np.float32) - known_rc[None, :, :].astype(np.float32)
    dist2 = np.sum(diff * diff, axis=-1)

    k = min(k_neighbors, known_rc.shape[0])
    # 取距离最近的 k 个已知格子做高斯核加权（避免远端不相关区域串色）
    nn_idx = np.argpartition(dist2, kth=k - 1, axis=1)[:, :k]
    nn_d2 = np.take_along_axis(dist2, nn_idx, axis=1)
    weights = np.exp(-nn_d2 / (2.0 * sigma * sigma))
    weights_sum = np.sum(weights, axis=1, keepdims=True)
    # 极端稀疏下若高斯权重下溢，回退为反距离权重
    tiny = weights_sum[:, 0] < 1e-12
    if np.any(tiny):
        inv = 1.0 / (nn_d2[tiny] + 1e-6)
        weights[tiny] = inv
        weights_sum[tiny] = np.sum(inv, axis=1, keepdims=True)
    weights = weights / weights_sum

    nn_vecs = known_vecs[nn_idx]  # (N_miss, k, D)
    interp = np.einsum("mk,mkd->md", weights, nn_vecs)
    latent[~known] = interp
    return latent


def decode_from_latent(
    codec: Emu3VideoCodec,
    latent_hwc: np.ndarray,
    mode: int,
) -> list[Image.Image]:
    """绕过离散查表，直接将 (rows, cols, D) 连续潜向量送入 Emu3 的 post_quant_conv 与 decoder。"""
    import torch

    if mode not in (MODE_FRAME_2D, MODE_CLIP_3D_INDEP):
        raise ValueError(f"仅支持 MODE_FRAME_2D 或 MODE_CLIP_3D_INDEP，实际为 {mode}")

    rows, cols, dim = latent_hwc.shape
    with torch.inference_mode():
        # 与 modeling_emu3visionvq.py L799-L815 完全一致的张量布局: (B=1, C=D, T=1, H=rows, W=cols)
        quant = (
            torch.from_numpy(latent_hwc)
            .to(device=codec.model.device, dtype=codec.model.dtype)
            .view(1, 1, rows, cols, dim)
            .permute(0, 4, 1, 2, 3)
            .contiguous()
        )
        quant2 = codec.model.post_quant_conv(quant)
        video = codec.model.decoder(
            quant2.permute(0, 2, 1, 3, 4),
            quant.permute(0, 2, 1, 3, 4),
        )
        video = video.reshape(
            1,
            codec.temporal_factor,
            codec.model.config.out_channels,
            rows * codec.spatial_factor,
            cols * codec.spatial_factor,
        )
        if mode == MODE_FRAME_2D:
            return codec._postprocess_batch(video[:, 0])
        return codec._postprocess_batch(video[0])


def decode_unit_r1(
    codec: Emu3VideoCodec,
    layout: TileLayout,
    anchors: list[int],
    received_details: dict[int, list[int]],
    mode: int,
) -> list[Image.Image]:
    """用策略 R1（锚点直接填补）重建单个时间单元对应的 1 帧（方式 A）或 4 帧（方式 B1）。"""
    import torch

    full_grid = complete_grid_r1_anchor_fill(layout, anchors, received_details)
    with torch.inference_mode():
        if mode == MODE_FRAME_2D:
            c = torch.tensor([full_grid], dtype=torch.long, device=codec.model.device)
            rec = codec.model.decode(c)  # (1, 3, H, W)
            return codec._postprocess_batch(rec)
        if mode == MODE_CLIP_3D_INDEP:
            c = torch.tensor([[full_grid]], dtype=torch.long, device=codec.model.device)
            rec = codec.model.decode(c)  # (1, 4, 3, H, W)
            return codec._postprocess_batch(rec[0])
        raise ValueError(f"不支持的模式: {mode}")


def decode_unit_r3(
    codec: Emu3VideoCodec,
    layout: TileLayout,
    anchors: list[int],
    received_details: dict[int, list[int]],
    embedding_table: np.ndarray,
    mode: int,
    k_neighbors: int = 8,
    sigma: float = 2.2,
) -> list[Image.Image]:
    """用策略 R3（4D 潜空间插值补全）重建单个时间单元对应的 1 帧（方式 A）或 4 帧（方式 B1）。"""
    latent = interpolate_latent_r3(
        layout=layout,
        anchors=anchors,
        received_details=received_details,
        embedding_table=embedding_table,
        k_neighbors=k_neighbors,
        sigma=sigma,
    )
    return decode_from_latent(codec, latent, mode)
