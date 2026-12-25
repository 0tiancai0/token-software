r"""阶段一实验：同一段短视频下对比 Emu3 方式 A（逐帧 2D）与方式 B（4 帧时空联合 3D）。

运行示例（在 token-software 仓库根目录执行）：
    .\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step1_compare_ab
    .\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step1_compare_ab --video path/to/clip.mp4 --sample-fps 4 --max-frames 16 --size 256
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .generate_sample_video import _encode_frames_to_mp4, generate_patrol_clips
from .video_codec import Emu3VideoCodec
from .video_packet import (
    MODE_CLIP_3D_INDEP,
    MODE_FRAME_2D,
    MODE_SEQ_3D_CAUSAL,
    VideoPacket,
    VideoTokenUnit,
    byte_breakdown,
    pack,
    unpack,
)


@dataclass
class SampledFrame:
    frame_idx: int
    timestamp_ms: int
    image: Image.Image


def sample_video_frames(video_path: Path, sample_fps: float, max_frames: int) -> tuple[list[SampledFrame], dict]:
    """使用 OpenCV 按目标帧率抽帧，保留精确的原始帧序号与毫秒级时间戳。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频文件: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 12.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    step = max(1, round(native_fps / sample_fps))
    sampled: list[SampledFrame] = []
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ts_ms = round(idx * 1000.0 / native_fps)
            sampled.append(SampledFrame(frame_idx=idx, timestamp_ms=ts_ms, image=Image.fromarray(rgb)))
            if len(sampled) >= max_frames:
                break
        idx += 1
    cap.release()

    # 对齐到 4 的整数倍，保证方式 A 与方式 B1/B2 对比完全相同的帧集合
    usable = (len(sampled) // 4) * 4
    if usable == 0:
        raise ValueError(f"抽帧后可用帧数不足 4 帧（当前 {len(sampled)} 帧），无法运行 4 帧时空压缩对比")
    sampled = sampled[:usable]

    effective_fps = native_fps / step
    duration_s = usable / effective_fps
    meta = {
        "video_path": str(video_path),
        "video_bytes": video_path.stat().st_size,
        "native_fps": native_fps,
        "native_resolution": [width, height],
        "total_native_frames": total_frames,
        "sample_step": step,
        "effective_sample_fps": effective_fps,
        "sampled_frame_count": usable,
        "covered_duration_s": duration_s,
    }
    return sampled, meta


def compute_quality_metrics(orig_frames: list[Image.Image], recon_frames: list[Image.Image]) -> dict:
    psnrs: list[float] = []
    ssims: list[float] = []
    for o, r in zip(orig_frames, recon_frames):
        a = np.asarray(o.convert("RGB"), dtype=np.uint8)
        b = np.asarray(r.convert("RGB"), dtype=np.uint8)
        psnrs.append(float(peak_signal_noise_ratio(a, b, data_range=255)))
        ssims.append(float(structural_similarity(a, b, channel_axis=2, data_range=255)))
    return {
        "mean_psnr_db": round(float(np.mean(psnrs)), 3),
        "min_psnr_db": round(float(np.min(psnrs)), 3),
        "mean_ssim": round(float(np.mean(ssims)), 4),
        "min_ssim": round(float(np.min(ssims)), 4),
        "per_frame_psnr_db": [round(x, 3) for x in psnrs],
        "per_frame_ssim": [round(x, 4) for x in ssims],
    }


def compute_adjacent_token_stability(grids: list[list[list[int]]]) -> dict:
    """计算相邻网格间完全相同 Token ID 的比例（为阶段二时序差分与分级传输提供实测依据）。"""
    if len(grids) < 2:
        return {"pair_count": 0, "mean_identical_ratio": 0.0, "per_pair_identical_ratio": []}
    ratios: list[float] = []
    for g1, g2 in zip(grids[:-1], grids[1:]):
        a = np.asarray(g1, dtype=np.int32)
        b = np.asarray(g2, dtype=np.int32)
        ratios.append(float(np.mean(a == b)))
    return {
        "pair_count": len(ratios),
        "mean_identical_ratio": round(float(np.mean(ratios)), 4),
        "per_pair_identical_ratio": [round(x, 4) for x in ratios],
    }


def build_contact_sheet(
    orig: list[Image.Image],
    rec_a: list[Image.Image],
    rec_b1: list[Image.Image],
    rec_b2: list[Image.Image],
    sampled: list[SampledFrame],
    out_path: Path,
) -> None:
    """生成 4 行 × 4 列可视化对比图（均匀抽取 4 个时间点，每列对比原图与三种重建）。"""
    pick = np.linspace(0, len(orig) - 1, min(4, len(orig)), dtype=int).tolist()
    w, h = orig[0].size
    pad = 8
    label_w = 156
    header_h = 28
    rows_spec = [
        ("Original (Resized)", orig),
        ("Method A: 2D Frame", rec_a),
        ("Method B1: 3D Clip4", rec_b1),
        ("Method B2: 3D Causal", rec_b2),
    ]
    canvas_w = label_w + len(pick) * (w + pad) + pad
    canvas_h = header_h + len(rows_spec) * (h + pad) + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (246, 247, 250))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for col_i, f_i in enumerate(pick):
        x = label_w + col_i * (w + pad)
        sf = sampled[f_i]
        draw.text((x + 4, 8), f"t={sf.timestamp_ms}ms (idx={sf.frame_idx})", fill=(25, 30, 40), font=font)

    for row_i, (name, imgs) in enumerate(rows_spec):
        y = header_h + row_i * (h + pad)
        draw.text((10, y + h // 2 - 6), name, fill=(25, 30, 40), font=font)
        for col_i, f_i in enumerate(pick):
            x = label_w + col_i * (w + pad)
            sheet.paste(imgs[f_i], (x, y))

    sheet.save(out_path)


def save_side_by_side_video(
    orig: list[Image.Image],
    rec_a: list[Image.Image],
    rec_b1: list[Image.Image],
    fps: float,
    out_mp4: Path,
) -> None:
    """导出三联对照视频（左：原图｜中：方式 A 逐帧｜右：方式 B1 4 帧时空）。"""
    w, h = orig[0].size
    header_h = 24
    panel_w = w * 3 + 8
    panel_h = h + header_h
    # H.264 要求宽高为偶数
    panel_w += panel_w % 2
    panel_h += panel_h % 2
    font = ImageFont.load_default()

    raw_chunks = []
    for i in range(len(orig)):
        frame = Image.new("RGB", (panel_w, panel_h), (20, 24, 32))
        draw = ImageDraw.Draw(frame)
        draw.text((8, 6), f"Original (f{i:02d})", fill=(235, 240, 245), font=font)
        draw.text((w + 12, 6), "Method A (2D Frame)", fill=(130, 220, 255), font=font)
        draw.text((2 * w + 16, 6), "Method B1 (3D Clip4, 1/4 tok)", fill=(140, 245, 165), font=font)
        frame.paste(orig[i], (0, header_h))
        frame.paste(rec_a[i], (w + 4, header_h))
        frame.paste(rec_b1[i], (2 * w + 8, header_h))
        raw_chunks.append(frame.tobytes())

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{panel_w}x{panel_h}",
        "-r",
        f"{fps:.2f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, input=b"".join(raw_chunks), check=True)


def run_experiment(args: argparse.Namespace) -> dict:
    base_dir = Path(__file__).resolve().parent
    if args.video is None:
        src_mp4, _ = generate_patrol_clips(base_dir / "sample_videos")
        video_path = src_mp4
    else:
        video_path = args.video

    sampled, video_meta = sample_video_frames(video_path, args.sample_fps, args.max_frames)
    raw_images = [sf.image for sf in sampled]
    fps_x100 = round(video_meta["effective_sample_fps"] * 100)
    duration_s = video_meta["covered_duration_s"]

    codec = Emu3VideoCodec(device=args.device)
    print(
        f"已加载 Emu3-VisionTokenizer | 设备={codec.model.device} | "
        f"空间压缩={codec.spatial_factor}x | 时间压缩={codec.temporal_factor}x | 码本={codec.codebook_size}"
    )

    # 先预热一次 CUDA，避免首次 kernel 编译污染耗时测量
    if codec.model.device.type == "cuda":
        _ = codec.run_frame_2d([raw_images[0]], long_edge=args.size)

    # 1. 方式 A：逐帧 2D 编码
    aligned, grids_a, rec_a, timing_a = codec.run_frame_2d(raw_images, long_edge=args.size)
    units_a = [
        VideoTokenUnit(
            unit_idx=i,
            start_frame_idx=sampled[i].frame_idx,
            end_frame_idx=sampled[i].frame_idx,
            start_ts_ms=sampled[i].timestamp_ms,
            end_ts_ms=sampled[i].timestamp_ms,
            grid=grids_a[i],
        )
        for i in range(len(sampled))
    ]
    pkt_a = VideoPacket(
        task_id=args.task_id,
        mode=MODE_FRAME_2D,
        temporal_factor=1,
        sample_fps_x100=fps_x100,
        units=units_a,
        question=args.question,
    )
    bin_a = pack(pkt_a)
    assert unpack(bin_a) == pkt_a, "方式 A EV01 二进制回读不一致"

    # 2. 方式 B1：独立 4 帧时空切片（GOP=4）
    _, grids_b1, rec_b1, timing_b1 = codec.run_clip_3d_indep(raw_images, long_edge=args.size)
    units_b1 = [
        VideoTokenUnit(
            unit_idx=c,
            start_frame_idx=sampled[c * 4].frame_idx,
            end_frame_idx=sampled[c * 4 + 3].frame_idx,
            start_ts_ms=sampled[c * 4].timestamp_ms,
            end_ts_ms=sampled[c * 4 + 3].timestamp_ms,
            grid=grids_b1[c],
        )
        for c in range(len(grids_b1))
    ]
    pkt_b1 = VideoPacket(
        task_id=args.task_id,
        mode=MODE_CLIP_3D_INDEP,
        temporal_factor=4,
        sample_fps_x100=fps_x100,
        units=units_b1,
        question=args.question,
    )
    bin_b1 = pack(pkt_b1)
    assert unpack(bin_b1) == pkt_b1, "方式 B1 EV01 二进制回读不一致"

    # 3. 方式 B2：整段连续因果 3D 序列
    _, grids_b2, rec_b2, timing_b2 = codec.run_seq_3d_causal(raw_images, long_edge=args.size)
    units_b2 = [
        VideoTokenUnit(
            unit_idx=c,
            start_frame_idx=sampled[c * 4].frame_idx,
            end_frame_idx=sampled[c * 4 + 3].frame_idx,
            start_ts_ms=sampled[c * 4].timestamp_ms,
            end_ts_ms=sampled[c * 4 + 3].timestamp_ms,
            grid=grids_b2[c],
        )
        for c in range(len(grids_b2))
    ]
    pkt_b2 = VideoPacket(
        task_id=args.task_id,
        mode=MODE_SEQ_3D_CAUSAL,
        temporal_factor=4,
        sample_fps_x100=fps_x100,
        units=units_b2,
        question=args.question,
    )
    bin_b2 = pack(pkt_b2)
    assert unpack(bin_b2) == pkt_b2, "方式 B2 EV01 二进制回读不一致"

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    # 始终用完全相同的 aligned 帧、同分辨率、同抽帧率编码一份 H.264 (CRF=23) 作为严格同口径对照
    fair_mp4_path = out_dir / "baseline_h264_same_frames.mp4"
    _encode_frames_to_mp4(aligned, fair_mp4_path, fps=max(1, round(video_meta["effective_sample_fps"])), crf=23)
    fair_mp4_bytes = fair_mp4_path.stat().st_size

    (out_dir / "packet_method_a.bin").write_bytes(bin_a)
    (out_dir / "packet_method_b1.bin").write_bytes(bin_b1)
    (out_dir / "packet_method_b2.bin").write_bytes(bin_b2)

    build_contact_sheet(aligned, rec_a, rec_b1, rec_b2, sampled, out_dir / "compare_grid.png")
    save_side_by_side_video(aligned, rec_a, rec_b1, video_meta["effective_sample_fps"], out_dir / "side_by_side.mp4")

    def summarize(label: str, pkt: VideoPacket, raw_bytes: bytes, timing, grids, rec):
        bd = byte_breakdown(pkt)
        qual = compute_quality_metrics(aligned, rec)
        stab = compute_adjacent_token_stability(grids)
        bitrate_kbps = (len(raw_bytes) * 8.0) / (duration_s * 1000.0)
        return {
            "label": label,
            "num_units": len(pkt.units),
            "grid_shape": [len(grids[0]), len(grids[0][0])],
            "bytes": bd,
            "packet_bytes": len(raw_bytes),
            "effective_bitrate_kbps": round(bitrate_kbps, 2),
            "encode_ms_total": round(timing.encode_ms, 2),
            "encode_ms_per_frame": round(timing.encode_ms / len(aligned), 2),
            "decode_ms_total": round(timing.decode_ms, 2),
            "decode_ms_per_frame": round(timing.decode_ms / len(aligned), 2),
            "peak_vram_mb": round(timing.peak_vram_mb, 1),
            "quality": qual,
            "adjacent_grid_stability": stab,
        }

    results = {
        "device": str(codec.model.device),
        "resized_resolution": list(aligned[0].size),
        "question": args.question,
        "video_meta": video_meta,
        "h264_fair_same_frames_bytes": fair_mp4_bytes,
        "h264_fair_bitrate_kbps": round((fair_mp4_bytes * 8.0) / (duration_s * 1000.0), 2),
        "methods": {
            "method_a_frame_2d": summarize("方式 A：逐帧 2D 编码", pkt_a, bin_a, timing_a, grids_a, rec_a),
            "method_b1_clip_3d_indep": summarize("方式 B1：独立 4 帧 3D 切片", pkt_b1, bin_b1, timing_b1, grids_b1, rec_b1),
            "method_b2_seq_3d_causal": summarize("方式 B2：连续因果 3D 序列", pkt_b2, bin_b2, timing_b2, grids_b2, rec_b2),
        },
    }
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # 控制台打印清晰对比表
    print("\n=== 阶段一实验对比结果 ===")
    print(f"输入视频: {video_meta['video_path']} ({video_meta['video_bytes']} B, {video_meta['native_resolution'][0]}x{video_meta['native_resolution'][1]}@{video_meta['native_fps']:.1f}fps)")
    print(
        f"同口径 H.264 ({aligned[0].size[0]}x{aligned[0].size[1]}@{video_meta['effective_sample_fps']:.1f}fps, "
        f"{len(aligned)} 帧, CRF=23): {fair_mp4_bytes} B ({results['h264_fair_bitrate_kbps']} kbps)"
    )
    print(f"抽帧设置: {len(aligned)} 帧 ({aligned[0].size[0]}x{aligned[0].size[1]}), 覆盖 {duration_s:.2f}s @ {video_meta['effective_sample_fps']:.2f}fps")
    print("-" * 105)
    print(f"{'方案':<24} {'单元数':>6} {'Token数':>8} {'EV01包(B)':>10} {'码率(kbps)':>10} {'编/解(ms)':>14} {'显存(MB)':>9} {'PSNR(dB)':>9} {'SSIM':>7}")
    print("-" * 105)
    for m in results["methods"].values():
        print(
            f"{m['label']:<22} {m['num_units']:>6} {m['bytes']['total_tokens']:>8} "
            f"{m['packet_bytes']:>10} {m['effective_bitrate_kbps']:>10.2f} "
            f"{m['encode_ms_total']:>6.1f}/{m['decode_ms_total']:<7.1f} "
            f"{m['peak_vram_mb']:>9.1f} {m['quality']['mean_psnr_db']:>9.2f} {m['quality']['mean_ssim']:>7.4f}"
        )
    print("-" * 105)
    print(f"结果已保存至: {out_dir.resolve()}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=None, help="自定义输入视频路径（默认自动生成巡检测试短片）")
    parser.add_argument("--sample-fps", type=float, default=4.0, help="抽帧目标帧率（默认 4 fps）")
    parser.add_argument("--max-frames", type=int, default=16, help="最多抽取帧数，自动向下对齐到 4 的倍数（默认 16）")
    parser.add_argument("--size", type=int, default=256, help="图像长边像素数，64~512 且为 8 的倍数（默认 256）")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--task-id", type=int, default=101)
    parser.add_argument("--question", type=str, default="画面中移动的红白色箱子往哪个方向移动？")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "outputs" / "step1_compare")
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
