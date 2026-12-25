r"""阶段二原型：视频弱网时空分组、分级保护（Tier-0/1/2）、零训练潜空间恢复（R1 vs R3）与定向补传闭环。

运行示例（在 token-software 仓库根目录执行）：
    # 1) 真实实验室视频 · 10 fps + 方式 B1（连续画面，演示电脑前人物/屏幕 ROI 补传）
    .\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step2_tiered_retransmit ^
        --video <video.mp4> --mode clip_3d --sample-fps 10 --max-frames 16 ^
        --roi-unit 2 --roi-box 0.25,0.05,0.72,0.85 --question "画面中电脑前的人在做什么？"

    # 2) 真实实验室视频 · 1.5 fps + 方式 A（全程巡检，演示 t=6.7s 桌上机器人 ROI 补传）
    .\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step2_tiered_retransmit ^
        --video <video.mp4> --mode frame_2d --sample-fps 1.5 --max-frames 16 ^
        --roi-unit 10 --roi-box 0.35,0.18,0.68,0.82 --question "工作台上放着什么设备？"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .generate_sample_video import _encode_frames_to_mp4, generate_patrol_clips
from .latent_restore import decode_unit_r1, decode_unit_r3
from .spatial_tiling import TileLayout, build_tile_layout, score_and_tier_units
from .step1_compare_ab import sample_video_frames
from .tiered_packet import (
    FeedbackRequest,
    ReceiverSession,
    SenderSession,
    pack_ef01,
)
from .video_codec import Emu3VideoCodec
from .video_packet import MODE_CLIP_3D_INDEP, MODE_FRAME_2D


def _parse_roi_box(spec: str) -> tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi-box 必须是 y0,x0,y1,x1 四个 [0,1] 浮点数")
    return parts[0], parts[1], parts[2], parts[3]


def _metrics_full_and_roi(
    orig_frames: list[Image.Image],
    recon_frames: list[Image.Image],
    roi_frame_indices: list[int],
    roi_box: tuple[float, float, float, float],
) -> dict[str, float]:
    psnrs, ssims = [], []
    for o, r in zip(orig_frames, recon_frames):
        a = np.asarray(o.convert("RGB"), dtype=np.uint8)
        b = np.asarray(r.convert("RGB"), dtype=np.uint8)
        psnrs.append(float(peak_signal_noise_ratio(a, b, data_range=255)))
        ssims.append(float(structural_similarity(a, b, channel_axis=2, data_range=255)))

    y0, x0, y1, x1 = roi_box
    h, w = orig_frames[0].height, orig_frames[0].width
    ry0, ry1 = max(0, int(round(y0 * h))), min(h, int(round(y1 * h)))
    rx0, rx1 = max(0, int(round(x0 * w))), min(w, int(round(x1 * w)))
    roi_psnrs, roi_ssims = [], []
    for fi in roi_frame_indices:
        a = np.asarray(orig_frames[fi].convert("RGB"), dtype=np.uint8)[ry0:ry1, rx0:rx1]
        b = np.asarray(recon_frames[fi].convert("RGB"), dtype=np.uint8)[ry0:ry1, rx0:rx1]
        roi_psnrs.append(float(peak_signal_noise_ratio(a, b, data_range=255)))
        win = min(7, a.shape[0], a.shape[1])
        if win % 2 == 0:
            win = max(3, win - 1)
        roi_ssims.append(float(structural_similarity(a, b, channel_axis=2, data_range=255, win_size=win)))

    return {
        "full_psnr_db": round(float(np.mean(psnrs)), 3),
        "full_ssim": round(float(np.mean(ssims)), 4),
        "roi_psnr_db": round(float(np.mean(roi_psnrs)), 3),
        "roi_ssim": round(float(np.mean(roi_ssims)), 4),
    }


def _decode_all_units(
    codec: Emu3VideoCodec,
    rx: ReceiverSession,
    embedding_table: np.ndarray,
    strategy: str,
) -> list[Image.Image]:
    assert rx.layout is not None and rx.mode is not None
    frames: list[Image.Image] = []
    for u_idx in range(len(rx.anchors)):
        anc = rx.anchors[u_idx]
        det = rx.received_details.get(u_idx, {})
        if strategy == "r1":
            frames.extend(decode_unit_r1(codec, rx.layout, anc, det, rx.mode))
        elif strategy == "r3":
            frames.extend(decode_unit_r3(codec, rx.layout, anc, det, embedding_table, rx.mode))
        else:
            raise ValueError(f"未知恢复策略: {strategy}")
    return frames


def _render_protection_overlay(
    image: Image.Image,
    layout: TileLayout,
    tier0_groups: set[int],
    retrans_groups: set[int],
    roi_box: tuple[float, float, float, float],
) -> Image.Image:
    """绘制仿公众号 AdapToC 风格的分级保护网格叠加图：绿=强保护锚点，橙=Tier-0 细节，蓝=定向补传，灰=未发背景。"""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size
    cell_w = w / layout.cols
    cell_h = h / layout.rows

    for tile in layout.tiles:
        x0 = round(tile.c0 * cell_w)
        y0 = round(tile.r0 * cell_h)
        x1 = round(tile.c1 * cell_w) - 1
        y1 = round(tile.r1 * cell_h) - 1
        if tile.group_id in retrans_groups:
            fill = (35, 130, 245, 105)   # 蓝色：接收端按需补传块
            outline = (70, 170, 255, 220)
        elif tile.group_id in tier0_groups:
            fill = (245, 145, 30, 95)    # 橙色：首包 Tier-0 高价值细节
            outline = (255, 175, 60, 210)
        else:
            fill = (115, 122, 135, 105)  # 灰色：未发送细节（仅保留锚点）
            outline = (180, 185, 195, 160)
        draw.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=1)

        # 绿色强保护锚点格
        ar, ac = tile.anchor_pos
        ax0 = round(ac * cell_w)
        ay0 = round(ar * cell_h)
        ax1 = round((ac + 1) * cell_w) - 1
        ay1 = round((ar + 1) * cell_h) - 1
        draw.rectangle([ax0, ay0, ax1, ay1], fill=(35, 200, 95, 215), outline=(220, 255, 230, 255), width=1)

    # 白色虚/实线标出任务关注 ROI 框
    ry0, rx0, ry1, rx1 = roi_box
    draw.rectangle(
        [round(rx0 * w), round(ry0 * h), round(rx1 * w) - 1, round(ry1 * h) - 1],
        outline=(255, 255, 255, 255),
        width=2,
    )
    return Image.alpha_composite(base, overlay).convert("RGB")


def _draw_roi_rect(image: Image.Image, roi_box: tuple[float, float, float, float], color=(255, 235, 70)) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    y0, x0, y1, x1 = roi_box
    draw.rectangle([round(x0 * w), round(y0 * h), round(x1 * w) - 1, round(y1 * h) - 1], outline=color, width=2)
    return out


def _save_stage2_visuals(
    orig: Image.Image,
    overlay: Image.Image,
    r1_init: Image.Image,
    r3_init: Image.Image,
    r3_after: Image.Image,
    full_rec: Image.Image,
    roi_box: tuple[float, float, float, float],
    captions: list[str],
    out_dir: Path,
) -> None:
    panels = [
        _draw_roi_rect(orig, roi_box),
        overlay,
        _draw_roi_rect(r1_init, roi_box),
        _draw_roi_rect(r3_init, roi_box),
        _draw_roi_rect(r3_after, roi_box),
        _draw_roi_rect(full_rec, roi_box),
    ]
    w, h = orig.size
    pad = 10
    top_h = 34
    legend_h = 26
    canvas_w = len(panels) * (w + pad) + pad
    canvas_h = top_h + h + legend_h + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (246, 248, 252))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for idx, (img, cap) in enumerate(zip(panels, captions)):
        x = pad + idx * (w + pad)
        lines = cap.split("\n")
        for li, line in enumerate(lines[:2]):
            draw.text((x + 2, 4 + li * 13), line, fill=(22, 28, 38), font=font)
        sheet.paste(img, (x, top_h))

    # 底部图例
    ly = top_h + h + 7
    lx = pad
    legend_items = [
        ((35, 200, 95), "Green: Strong Anchor (Tier-0)"),
        ((245, 145, 30), "Orange: Tier-0 Detail"),
        ((35, 130, 245), "Blue: On-Demand Retransmit"),
        ((130, 136, 148), "Gray: Unsent Background"),
    ]
    for color, text in legend_items:
        draw.rectangle([lx, ly + 1, lx + 12, ly + 13], fill=color, outline=(40, 45, 55))
        draw.text((lx + 17, ly + 1), text, fill=(30, 35, 45), font=font)
        lx += 205
    sheet.save(out_dir / "adapto_grid_overview.png")

    # 局部 ROI 3x 放大对比图（直观检验首轮 vs 补传后的细节提升）
    y0, x0, y1, x1 = roi_box
    crop_box = (
        max(0, int(round(x0 * w))),
        max(0, int(round(y0 * h))),
        min(w, int(round(x1 * w))),
        min(h, int(round(y1 * h))),
    )
    zoom_sources = [
        ("Original ROI", orig),
        ("Tier-0 R1 (Anchor)", r1_init),
        ("Tier-0 R3 (Latent)", r3_init),
        ("After ROI Retrans", r3_after),
        ("Full 100% Tokens", full_rec),
    ]
    cw, ch = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
    scale = 3
    zw, zh = cw * scale, ch * scale
    z_sheet = Image.new("RGB", (len(zoom_sources) * (zw + pad) + pad, 26 + zh + pad), (246, 248, 252))
    z_draw = ImageDraw.Draw(z_sheet)
    for idx, (title, src) in enumerate(zoom_sources):
        x = pad + idx * (zw + pad)
        z_draw.text((x + 2, 7), title, fill=(22, 28, 38), font=font)
        patch = src.crop(crop_box).resize((zw, zh), Image.Resampling.NEAREST)
        z_sheet.paste(patch, (x, 26))
    z_sheet.save(out_dir / "roi_zoom_compare.png")


def run_step2(args: argparse.Namespace) -> dict:
    base_dir = Path(__file__).resolve().parent
    if args.video is None:
        src_mp4, _ = generate_patrol_clips(base_dir / "sample_videos")
        video_path = src_mp4
    else:
        video_path = args.video

    mode = MODE_FRAME_2D if args.mode == "frame_2d" else MODE_CLIP_3D_INDEP
    sampled, video_meta = sample_video_frames(video_path, args.sample_fps, args.max_frames)
    raw_images = [sf.image for sf in sampled]
    duration_s = video_meta["covered_duration_s"]

    codec = Emu3VideoCodec(device=args.device)
    embedding_table = codec.model.quantize.embedding.weight.detach().float().cpu().numpy()

    if codec.model.device.type == "cuda":
        _ = codec.run_frame_2d([raw_images[0]], long_edge=args.size)

    # 1. 编码取得全量视觉 Token 网格与全量基线重建
    if mode == MODE_FRAME_2D:
        aligned, grids, full_recon_direct, enc_timing = codec.run_frame_2d(raw_images, long_edge=args.size)
        unit_metas = [
            (sf.frame_idx, sf.frame_idx, sf.timestamp_ms, sf.timestamp_ms) for sf in sampled
        ]
    else:
        aligned, grids, full_recon_direct, enc_timing = codec.run_clip_3d_indep(raw_images, long_edge=args.size)
        unit_metas = [
            (
                sampled[c * 4].frame_idx,
                sampled[c * 4 + 3].frame_idx,
                sampled[c * 4].timestamp_ms,
                sampled[c * 4 + 3].timestamp_ms,
            )
            for c in range(len(grids))
        ]

    rows, cols = len(grids[0]), len(grids[0][0])
    layout = build_tile_layout(rows, cols, target_blocks=args.target_blocks)
    tier_plans = score_and_tier_units(
        grids=grids,
        embedding_table=embedding_table,
        layout=layout,
        tier0_ratio=args.tier0_ratio,
        tier1_cum_ratio=args.tier1_ratio,
    )

    roi_box = _parse_roi_box(args.roi_box)
    roi_unit = min(max(0, args.roi_unit), len(grids) - 1)
    roi_groups = layout.blocks_overlapping_box(*roi_box)
    roi_targets = [(roi_unit, g) for g in roi_groups]
    if mode == MODE_FRAME_2D:
        roi_frame_indices = [roi_unit]
        showcase_frame_idx = roi_unit
    else:
        roi_frame_indices = [roi_unit * 4 + k for k in range(4)]
        showcase_frame_idx = roi_unit * 4 + 1  # 4 帧切片中清晰度最稳定的中前帧

    # 同口径 H.264 基线（完全相同的 aligned 帧）
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    h264_path = out_dir / "baseline_h264_same_frames.mp4"
    _encode_frames_to_mp4(aligned, h264_path, fps=max(1, round(video_meta["effective_sample_fps"])), crf=23)
    h264_bytes = h264_path.stat().st_size

    # 2. 阶段二主闭环：首包 Tier-0 (~30%) -> 定向 ROI 补传 -> 异常反馈容错测试
    tx = SenderSession(args.task_id, mode, layout, unit_metas, grids, tier_plans, question=args.question)
    rx = ReceiverSession()

    ev02_init = tx.build_initial_packet(max_tier=0)
    rx.apply_packet(ev02_init)
    cov_init = rx.coverage_stats()
    init_r1_frames = _decode_all_units(codec, rx, embedding_table, strategy="r1")
    init_r3_frames = _decode_all_units(codec, rx, embedding_table, strategy="r3")
    m_init_r1 = _metrics_full_and_roi(aligned, init_r1_frames, roi_frame_indices, roi_box)
    m_init_r3 = _metrics_full_and_roi(aligned, init_r3_frames, roi_frame_indices, roi_box)

    # 接收端发现 ROI 存在缺失块 -> 发出 EF01 定向补传请求
    ef01_round1 = rx.build_feedback_for_targets(roi_targets, round_id=1)
    retrans_round1_stats = {
        "feedback_bytes": 0,
        "delta_bytes": 0,
        "sent_blocks": [],
        "already_covered": ef01_round1 is None,
    }
    if ef01_round1 is not None:
        res1 = tx.handle_feedback(ef01_round1)
        assert res1.packet_bytes is not None
        assert not res1.skipped_duplicate and not res1.rejected_invalid
        rx.apply_packet(res1.packet_bytes)
        retrans_round1_stats = {
            "feedback_bytes": len(ef01_round1),
            "delta_bytes": len(res1.packet_bytes),
            "sent_blocks": res1.sent_blocks,
            "already_covered": False,
        }

    # 确认闭环终止：再次针对同一 ROI 生成反馈应返回 None
    ef01_round2_check = rx.build_feedback_for_targets(roi_targets, round_id=2)
    assert ef01_round2_check is None, "ROI 全覆盖后接收端应终止补传请求"

    # 异常容错实测：构造包含「重复请求已发块 + 越界 unit_idx/group_id」的恶意反馈包
    probe_dup = roi_targets[0]
    probe_invalid_g = (roi_unit, layout.num_groups + 5)
    probe_invalid_u = (len(grids) + 3, 0)
    fault_ef01 = pack_ef01(FeedbackRequest(args.task_id, 9, (probe_dup, probe_invalid_g, probe_invalid_u)))
    fault_res = tx.handle_feedback(fault_ef01)
    assert fault_res.packet_bytes is None
    assert probe_dup in fault_res.skipped_duplicate
    assert probe_invalid_g in fault_res.rejected_invalid and probe_invalid_u in fault_res.rejected_invalid

    cov_after = rx.coverage_stats()
    after_r1_frames = _decode_all_units(codec, rx, embedding_table, strategy="r1")
    after_r3_frames = _decode_all_units(codec, rx, embedding_table, strategy="r3")
    m_after_r1 = _metrics_full_and_roi(aligned, after_r1_frames, roi_frame_indices, roi_box)
    m_after_r3 = _metrics_full_and_roi(aligned, after_r3_frames, roi_frame_indices, roi_box)

    # 3. 另一档预算对照：中等弱网 Tier-0 + Tier-1 (~60% Token)
    tx_mid = SenderSession(args.task_id + 1, mode, layout, unit_metas, grids, tier_plans, question=args.question)
    rx_mid = ReceiverSession()
    ev02_mid = tx_mid.build_initial_packet(max_tier=1)
    rx_mid.apply_packet(ev02_mid)
    cov_mid = rx_mid.coverage_stats()
    mid_r3_frames = _decode_all_units(codec, rx_mid, embedding_table, strategy="r3")
    m_mid_r3 = _metrics_full_and_roi(aligned, mid_r3_frames, roi_frame_indices, roi_box)

    # 4. 全量 100% 预算对照 + 数学等价断言（R3(100%) == 标准 model.decode()）
    tx_full = SenderSession(args.task_id + 2, mode, layout, unit_metas, grids, tier_plans, question=args.question)
    rx_full = ReceiverSession()
    ev02_full = tx_full.build_initial_packet(max_tier=2)
    rx_full.apply_packet(ev02_full)
    full_r3_frames = _decode_all_units(codec, rx_full, embedding_table, strategy="r3")
    max_pixel_diff = max(
        int(np.max(np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))))
        for a, b in zip(full_recon_direct, full_r3_frames)
    )
    assert max_pixel_diff == 0, f"100% Token 下 R3 与原生 model.decode 存在像素偏差: {max_pixel_diff}"
    m_full = _metrics_full_and_roi(aligned, full_r3_frames, roi_frame_indices, roi_box)

    # 5. 输出仿公众号风格可视化图
    tier0_set = set(tier_plans[roi_unit].tier0_groups)
    retrans_set = {g for (u, g) in retrans_round1_stats["sent_blocks"] if u == roi_unit}
    overlay_img = _render_protection_overlay(aligned[showcase_frame_idx], layout, tier0_set, retrans_set, roi_box)
    captions = [
        f"Original (u={roi_unit})\n{aligned[0].width}x{aligned[0].height}",
        f"AdapToC Grid ({layout.tile_rows}x{layout.tile_cols})\nAnc:{layout.num_groups} T0:{len(tier0_set)} Retr:{len(retrans_set)}",
        f"Tier-0 R1 ({cov_init['coverage_ratio']*100:.1f}%)\nROI:{m_init_r1['roi_psnr_db']:.2f}dB / {len(ev02_init)}B",
        f"Tier-0 R3 ({cov_init['coverage_ratio']*100:.1f}%)\nROI:{m_init_r3['roi_psnr_db']:.2f}dB / {len(ev02_init)}B",
        f"After ROI Retrans ({cov_after['coverage_ratio']*100:.1f}%)\nROI:{m_after_r3['roi_psnr_db']:.2f}dB (+{retrans_round1_stats['delta_bytes']}B)",
        f"Full 100% ({len(ev02_full)}B)\nROI:{m_full['roi_psnr_db']:.2f}dB / Full:{m_full['full_psnr_db']:.2f}dB",
    ]
    _save_stage2_visuals(
        orig=aligned[showcase_frame_idx],
        overlay=overlay_img,
        r1_init=init_r1_frames[showcase_frame_idx],
        r3_init=init_r3_frames[showcase_frame_idx],
        r3_after=after_r3_frames[showcase_frame_idx],
        full_rec=full_r3_frames[showcase_frame_idx],
        roi_box=roi_box,
        captions=captions,
        out_dir=out_dir,
    )

    # 保存二进制样包供复核
    (out_dir / "ev02_initial_tier0.bin").write_bytes(ev02_init)
    if ef01_round1 is not None:
        (out_dir / "ef01_feedback_r1.bin").write_bytes(ef01_round1)
        (out_dir / "ev02_delta_r1.bin").write_bytes(res1.packet_bytes)

    def _kbps(nbytes: int) -> float:
        return round((nbytes * 8.0) / (duration_s * 1000.0), 2)

    total_closed_loop_forward = tx.forward_bytes_initial + tx.forward_bytes_retransmit
    total_closed_loop_all = total_closed_loop_forward + rx.feedback_bytes_sent

    report = {
        "mode": args.mode,
        "video_meta": video_meta,
        "resized_resolution": [aligned[0].width, aligned[0].height],
        "token_grid": [rows, cols],
        "tile_grid": [layout.tile_rows, layout.tile_cols],
        "num_groups_per_unit": layout.num_groups,
        "num_units": len(grids),
        "question": args.question,
        "roi_config": {
            "roi_unit": roi_unit,
            "roi_box": list(roi_box),
            "roi_group_ids": roi_groups,
            "showcase_frame_idx": showcase_frame_idx,
        },
        "baselines": {
            "h264_same_frames_bytes": h264_bytes,
            "h264_same_frames_kbps": _kbps(h264_bytes),
            "full_ev02_bytes": len(ev02_full),
            "full_ev02_kbps": _kbps(len(ev02_full)),
            "full_metrics": m_full,
            "r3_full_max_pixel_diff_vs_native": max_pixel_diff,
        },
        "stages": {
            "tier0_initial": {
                "coverage": cov_init,
                "forward_bytes": len(ev02_init),
                "forward_kbps": _kbps(len(ev02_init)),
                "vs_h264_saving_pct": round((1.0 - len(ev02_init) / h264_bytes) * 100.0, 2),
                "metrics_r1_anchor": m_init_r1,
                "metrics_r3_latent": m_init_r3,
            },
            "tier0_plus_roi_retransmit": {
                "coverage": cov_after,
                "retransmit_round1": retrans_round1_stats,
                "forward_bytes_total": total_closed_loop_forward,
                "feedback_bytes_total": rx.feedback_bytes_sent,
                "total_bytes_with_feedback": total_closed_loop_all,
                "total_kbps_with_feedback": _kbps(total_closed_loop_all),
                "vs_h264_saving_pct": round((1.0 - total_closed_loop_all / h264_bytes) * 100.0, 2),
                "metrics_r1_anchor": m_after_r1,
                "metrics_r3_latent": m_after_r3,
                "terminated_cleanly": ef01_round2_check is None,
                "fault_injection_verified": {
                    "skipped_duplicate": fault_res.skipped_duplicate,
                    "rejected_invalid": fault_res.rejected_invalid,
                },
            },
            "tier01_medium_budget": {
                "coverage": cov_mid,
                "forward_bytes": len(ev02_mid),
                "forward_kbps": _kbps(len(ev02_mid)),
                "vs_h264_saving_pct": round((1.0 - len(ev02_mid) / h264_bytes) * 100.0, 2),
                "metrics_r3_latent": m_mid_r3,
            },
        },
        "encode_ms_total": round(enc_timing.encode_ms, 2),
        "peak_vram_mb": round(enc_timing.peak_vram_mb, 1),
    }
    (out_dir / "results_step2.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 阶段二弱网分级与定向补传实测结果 ===")
    print(f"模式: {args.mode} | 单元数: {len(grids)} | 网格: {rows}x{cols} -> 分块: {layout.tile_rows}x{layout.tile_cols}={layout.num_groups} 块")
    print(f"同口径 H.264: {h264_bytes} B ({_kbps(h264_bytes)} kbps) | 100% Token 全量包: {len(ev02_full)} B ({_kbps(len(ev02_full))} kbps)")
    print(f"ROI 设定: unit={roi_unit}, box={roi_box}, 命中 {len(roi_groups)} 块, 实际补传 {len(retrans_round1_stats['sent_blocks'])} 块")
    print("-" * 112)
    print(f"{'阶段':<26} {'覆盖率':>7} {'前向(B)':>8} {'反馈(B)':>7} {'总码率(kbps)':>12} {'全图PSNR/SSIM':>16} {'ROI PSNR/SSIM':>16}")
    print("-" * 112)
    print(
        f"{'1a. Tier-0 首包 (R1锚点)':<23} {cov_init['coverage_ratio']*100:>6.1f}% {len(ev02_init):>8} {0:>7} "
        f"{_kbps(len(ev02_init)):>12.2f} {m_init_r1['full_psnr_db']:>7.2f}/{m_init_r1['full_ssim']:<7.4f} "
        f"{m_init_r1['roi_psnr_db']:>7.2f}/{m_init_r1['roi_ssim']:<7.4f}"
    )
    print(
        f"{'1b. Tier-0 首包 (R3潜插)':<23} {cov_init['coverage_ratio']*100:>6.1f}% {len(ev02_init):>8} {0:>7} "
        f"{_kbps(len(ev02_init)):>12.2f} {m_init_r3['full_psnr_db']:>7.2f}/{m_init_r3['full_ssim']:<7.4f} "
        f"{m_init_r3['roi_psnr_db']:>7.2f}/{m_init_r3['roi_ssim']:<7.4f}"
    )
    print(
        f"{'2.  Tier-0 + ROI补传(R3)':<24} {cov_after['coverage_ratio']*100:>6.1f}% {total_closed_loop_forward:>8} {rx.feedback_bytes_sent:>7} "
        f"{_kbps(total_closed_loop_all):>12.2f} {m_after_r3['full_psnr_db']:>7.2f}/{m_after_r3['full_ssim']:<7.4f} "
        f"{m_after_r3['roi_psnr_db']:>7.2f}/{m_after_r3['roi_ssim']:<7.4f}"
    )
    print(
        f"{'3.  Tier-0+1 60%预算(R3)':<23} {cov_mid['coverage_ratio']*100:>6.1f}% {len(ev02_mid):>8} {0:>7} "
        f"{_kbps(len(ev02_mid)):>12.2f} {m_mid_r3['full_psnr_db']:>7.2f}/{m_mid_r3['full_ssim']:<7.4f} "
        f"{m_mid_r3['roi_psnr_db']:>7.2f}/{m_mid_r3['roi_ssim']:<7.4f}"
    )
    print(
        f"{'4.  全量 100% Token':<24} {'100.0%':>7} {len(ev02_full):>8} {0:>7} "
        f"{_kbps(len(ev02_full)):>12.2f} {m_full['full_psnr_db']:>7.2f}/{m_full['full_ssim']:<7.4f} "
        f"{m_full['roi_psnr_db']:>7.2f}/{m_full['roi_ssim']:<7.4f}"
    )
    print("-" * 112)
    print(f"100% Token 下 R3 与原生 model.decode 最大像素误差: {max_pixel_diff} | 异常反馈拦截: PASS")
    print(f"结果已保存至: {out_dir.resolve()}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=None, help="输入视频路径（默认使用生成的巡检短片）")
    parser.add_argument("--mode", choices=["frame_2d", "clip_3d"], default="clip_3d")
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--target-blocks", type=int, default=48)
    parser.add_argument("--tier0-ratio", type=float, default=0.30)
    parser.add_argument("--tier1-ratio", type=float, default=0.60)
    parser.add_argument("--roi-unit", type=int, default=0, help="演示定向补传的目标时间单元编号")
    parser.add_argument("--roi-box", type=str, default="0.25,0.10,0.72,0.85", help="目标归一化框 y0,x0,y1,x1")
    parser.add_argument("--question", type=str, default="画面中关键目标的状态是什么？")
    parser.add_argument("--task-id", type=int, default=201)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "outputs" / "step2_tiered")
    args = parser.parse_args()
    run_step2(args)


if __name__ == "__main__":
    main()
