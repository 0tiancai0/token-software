"""通用视频视觉 Token 空间分块、锚点映射、4D 码本嵌入空间打分与 Tier-0/1/2 分层。

核心设计：
1. 原生适配任意 (rows, cols) 网格（如竖屏 32×18、横屏 18×32、方图 24×24 等），不重不漏覆盖全部格子。
2. 每个空间块固定选取几何中心作为强保护锚点（Anchor，始终归属 Tier-0），其余格子组成该块的细节载荷。
3. 在 Emu3 预训练 4 维码本嵌入空间（model.quantize.embedding.weight）计算空间细节复杂度与跨单元时间变化量，
   避免阶段一发现的「离散 Token ID 严格相等率 < 2%」失效问题。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TileSpec:
    """单个空间块的几何范围与锚点定义。"""

    group_id: int
    tile_r: int
    tile_c: int
    r0: int
    r1: int  # exclusive
    c0: int
    c1: int  # exclusive
    anchor_pos: tuple[int, int]
    detail_positions: tuple[tuple[int, int], ...]

    @property
    def num_tokens(self) -> int:
        return (self.r1 - self.r0) * (self.c1 - self.c0)


@dataclass(frozen=True)
class TileLayout:
    """整幅 (rows, cols) 视觉 Token 网格的分块拓扑。"""

    rows: int
    cols: int
    tile_rows: int
    tile_cols: int
    tiles: tuple[TileSpec, ...]

    @property
    def num_groups(self) -> int:
        return len(self.tiles)

    @property
    def total_tokens(self) -> int:
        return self.rows * self.cols

    def blocks_overlapping_box(self, y0: float, x0: float, y1: float, x1: float) -> list[int]:
        """根据归一化边界框 [y0, x0, y1, x1] ∈ [0, 1] 找出所有相交的空间块 group_id。"""
        if not (0.0 <= y0 < y1 <= 1.0 and 0.0 <= x0 < x1 <= 1.0):
            raise ValueError(f"ROI 归一化坐标无效: ({y0}, {x0}, {y1}, {x1})")
        r_start = max(0, min(self.rows - 1, int(math.floor(y0 * self.rows))))
        r_end = max(r_start + 1, min(self.rows, int(math.ceil(y1 * self.rows))))
        c_start = max(0, min(self.cols - 1, int(math.floor(x0 * self.cols))))
        c_end = max(c_start + 1, min(self.cols, int(math.ceil(x1 * self.cols))))

        hit: list[int] = []
        for t in self.tiles:
            if t.r0 < r_end and t.r1 > r_start and t.c0 < c_end and t.c1 > c_start:
                hit.append(t.group_id)
        return hit


def choose_tile_grid(rows: int, cols: int, target_blocks: int = 48) -> tuple[int, int]:
    """根据 (rows, cols) 自动选出最接近 target_blocks 的分块行列数 (tile_rows, tile_cols)。

    典型映射（默认 target_blocks=48）：
    - 竖屏 32×18 -> (8, 6) = 48 块，每块 4×3 = 12 Token
    - 横屏 18×32 -> (6, 8) = 48 块，每块 3×4 = 12 Token
    - 方图 24×24 -> (6, 6) = 36 块（与 AdapToC 原文一致）或最接近的因子组合
    """
    if rows <= 0 or cols <= 0:
        raise ValueError(f"网格尺寸必须为正整数: {rows}x{cols}")
    if target_blocks <= 0:
        raise ValueError("target_blocks 必须为正整数")

    # 优先对经典标准尺寸给出最整齐的精确划分
    if (rows, cols) == (32, 18) and target_blocks == 48:
        return (8, 6)
    if (rows, cols) == (18, 32) and target_blocks == 48:
        return (6, 8)
    if (rows, cols) == (24, 24) and target_blocks in (36, 48):
        return (6, 6)
    if (rows, cols) == (32, 18) and target_blocks == 12:
        return (4, 3)
    if (rows, cols) == (18, 32) and target_blocks == 12:
        return (3, 4)

    aspect = rows / cols
    tr = max(1, min(rows, round(math.sqrt(target_blocks * aspect))))
    tc = max(1, min(cols, round(target_blocks / tr)))
    return tr, tc


def build_tile_layout(
    rows: int,
    cols: int,
    tile_rows: int | None = None,
    tile_cols: int | None = None,
    target_blocks: int = 48,
) -> TileLayout:
    """构建覆盖 (rows, cols) 全网格的 TileLayout（支持整除与非整除边界自动切分）。"""
    if tile_rows is None or tile_cols is None:
        tile_rows, tile_cols = choose_tile_grid(rows, cols, target_blocks=target_blocks)
    if not (1 <= tile_rows <= rows and 1 <= tile_cols <= cols):
        raise ValueError(f"分块数 ({tile_rows}x{tile_cols}) 超出网格尺寸 ({rows}x{cols})")

    r_edges = [round(i * rows / tile_rows) for i in range(tile_rows + 1)]
    c_edges = [round(j * cols / tile_cols) for j in range(tile_cols + 1)]

    tiles: list[TileSpec] = []
    gid = 0
    for tr in range(tile_rows):
        r0, r1 = r_edges[tr], r_edges[tr + 1]
        for tc in range(tile_cols):
            c0, c1 = c_edges[tc], c_edges[tc + 1]
            ar = r0 + (r1 - r0) // 2
            ac = c0 + (c1 - c0) // 2
            details = tuple(
                (r, c)
                for r in range(r0, r1)
                for c in range(c0, c1)
                if (r, c) != (ar, ac)
            )
            tiles.append(
                TileSpec(
                    group_id=gid,
                    tile_r=tr,
                    tile_c=tc,
                    r0=r0,
                    r1=r1,
                    c0=c0,
                    c1=c1,
                    anchor_pos=(ar, ac),
                    detail_positions=details,
                )
            )
            gid += 1
    return TileLayout(rows=rows, cols=cols, tile_rows=tile_rows, tile_cols=tile_cols, tiles=tuple(tiles))


def extract_anchors_and_details(
    grid: list[list[int]], layout: TileLayout
) -> tuple[list[int], dict[int, list[int]]]:
    """按 TileLayout 从完整网格提取所有块的锚点 ID 列表与各块细节 ID 列表。"""
    anchors: list[int] = []
    details: dict[int, list[int]] = {}
    for tile in layout.tiles:
        ar, ac = tile.anchor_pos
        anchors.append(int(grid[ar][ac]))
        details[tile.group_id] = [int(grid[r][c]) for r, c in tile.detail_positions]
    return anchors, details


def _minmax_norm(values: np.ndarray) -> np.ndarray:
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax - vmin < 1e-9:
        return np.zeros_like(values, dtype=np.float64)
    return (values - vmin) / (vmax - vmin)


@dataclass
class UnitTierPlan:
    """单个时间单元的块级打分与 Tier-0/1/2 划分结果。"""

    unit_idx: int
    spatial_scores: list[float]
    temporal_scores: list[float]
    combined_scores: list[float]
    group_tiers: dict[int, int]  # group_id -> 0 | 1 | 2
    tier0_groups: list[int]
    tier1_groups: list[int]
    tier2_groups: list[int]
    tier0_token_count: int
    tier01_token_count: int
    total_token_count: int


def score_and_tier_units(
    grids: list[list[list[int]]],
    embedding_table: np.ndarray,
    layout: TileLayout,
    tier0_ratio: float = 0.30,
    tier1_cum_ratio: float = 0.60,
    spatial_weight: float = 0.65,
    roi_boost: dict[tuple[int, int], float] | None = None,
) -> list[UnitTierPlan]:
    """在 4D 码本嵌入空间为所有时间单元的每个空间块打分，并分配至 Tier-0 / Tier-1 / Tier-2。

    - 锚点 Token（每块 1 个）固定进入 Tier-0，保障整帧空间骨架不崩塌。
    - 细节块按综合价值分降序进入 Tier-0（达到 tier0_ratio 预算）、Tier-1（累计达到 tier1_cum_ratio）、Tier-2（其余）。
    """
    if not (0.0 < tier0_ratio < tier1_cum_ratio <= 1.0):
        raise ValueError("必须满足 0 < tier0_ratio < tier1_cum_ratio <= 1.0")
    if not (0.0 <= spatial_weight <= 1.0):
        raise ValueError("spatial_weight 必须在 [0, 1] 之间")

    emb = np.asarray(embedding_table, dtype=np.float32)  # (codebook_size, D)
    roi_boost = roi_boost or {}
    plans: list[UnitTierPlan] = []
    prev_means: np.ndarray | None = None

    total_tokens = layout.total_tokens
    anchor_tokens = layout.num_groups
    target_t0_tokens = max(anchor_tokens, int(math.floor(total_tokens * tier0_ratio)))
    target_t01_tokens = max(target_t0_tokens, int(math.floor(total_tokens * tier1_cum_ratio)))

    for u_idx, grid in enumerate(grids):
        g_arr = np.asarray(grid, dtype=np.int64)
        if g_arr.shape != (layout.rows, layout.cols):
            raise ValueError(f"单元 {u_idx} 网格形状 {g_arr.shape} 与布局 {(layout.rows, layout.cols)} 不匹配")

        vecs = emb[g_arr]  # (rows, cols, D)
        spatial = np.zeros(layout.num_groups, dtype=np.float64)
        cur_means = np.zeros((layout.num_groups, emb.shape[1]), dtype=np.float64)

        for tile in layout.tiles:
            block = vecs[tile.r0 : tile.r1, tile.c0 : tile.c1, :].reshape(-1, emb.shape[1])
            ar, ac = tile.anchor_pos
            anchor_vec = vecs[ar, ac, :]
            # 空间细节复杂度：块内各位置向量到本块锚点向量的平均 L2 距离
            spatial[tile.group_id] = float(np.mean(np.linalg.norm(block - anchor_vec, axis=1)))
            cur_means[tile.group_id] = np.mean(block, axis=0)

        if prev_means is None:
            temporal = np.zeros(layout.num_groups, dtype=np.float64)
            combined = _minmax_norm(spatial)
        else:
            temporal = np.linalg.norm(cur_means - prev_means, axis=1)
            combined = spatial_weight * _minmax_norm(spatial) + (1.0 - spatial_weight) * _minmax_norm(temporal)
        prev_means = cur_means

        for g_id in range(layout.num_groups):
            boost = roi_boost.get((u_idx, g_id), 0.0)
            if boost:
                combined[g_id] += boost

        # 按综合分降序（同分按 group_id 确定性排序）分配 Tier
        ranked = sorted(range(layout.num_groups), key=lambda gid: (-float(combined[gid]), gid))

        group_tiers: dict[int, int] = {}
        tier0_groups: list[int] = []
        tier1_groups: list[int] = []
        tier2_groups: list[int] = []

        acc_tokens = anchor_tokens
        for gid in ranked:
            detail_n = len(layout.tiles[gid].detail_positions)
            if acc_tokens + detail_n <= target_t0_tokens:
                group_tiers[gid] = 0
                tier0_groups.append(gid)
                acc_tokens += detail_n
            elif acc_tokens + detail_n <= target_t01_tokens:
                group_tiers[gid] = 1
                tier1_groups.append(gid)
                acc_tokens += detail_n
            else:
                group_tiers[gid] = 2
                tier2_groups.append(gid)

        t0_toks = anchor_tokens + sum(len(layout.tiles[g].detail_positions) for g in tier0_groups)
        t01_toks = t0_toks + sum(len(layout.tiles[g].detail_positions) for g in tier1_groups)

        plans.append(
            UnitTierPlan(
                unit_idx=u_idx,
                spatial_scores=[round(float(x), 5) for x in spatial],
                temporal_scores=[round(float(x), 5) for x in temporal],
                combined_scores=[round(float(x), 5) for x in combined],
                group_tiers=group_tiers,
                tier0_groups=sorted(tier0_groups),
                tier1_groups=sorted(tier1_groups),
                tier2_groups=sorted(tier2_groups),
                tier0_token_count=t0_toks,
                tier01_token_count=t01_toks,
                total_token_count=total_tokens,
            )
        )

    return plans
