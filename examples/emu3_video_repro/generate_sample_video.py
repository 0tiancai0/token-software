"""生成可公开复现的巡检视角测试短视频（平滑镜头摇移 + 移动高亮目标）。

说明：
- 优先使用本机真实风景底图（如 Windows 自带 ThemeC/img28.jpg）裁切平滑摇移，保留真实高频纹理（松树/山岩）与低频背景（天空/水面），
  以便公平评估 VQGAN 离散码本与 H.264 视频编码的细节保留能力。
- 若在无该壁纸的机器上运行，自动回退到可确定性复现的多纹理合成场景。
- 同时生成两份 H.264 MP4：
  1) sample_patrol_512x288_12fps.mp4（4 秒、12 fps、48 帧，模拟相机原始采集流）
  2) sample_patrol_256x144_4fps.mp4（同内容、同分辨率 256×144、同抽帧率 4 fps、16 帧，供同口径码率对照）
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_BG_CANDIDATES = [
    Path(r"C:\Windows\Web\Wallpaper\ThemeC\img28.jpg"),
    Path(r"C:\Windows\Web\Screen\img102.jpg"),
    Path(r"C:\Windows\Web\Screen\img100.jpg"),
]


def _load_or_build_canvas(width: int = 1280, height: int = 720, bg_path: Path | None = None) -> Image.Image:
    candidates = [bg_path] if bg_path is not None else DEFAULT_BG_CANDIDATES
    for p in candidates:
        if p is not None and p.is_file():
            with Image.open(p) as img:
                rgb = img.convert("RGB")
                return rgb.resize((width, height), Image.Resampling.BICUBIC)

    # 跨平台无外部素材时的确定性多纹理回退画布
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    sky = np.clip(1.0 - yy / (height * 0.65), 0.0, 1.0)
    r = 65 + 150 * sky + 18 * np.sin(xx / 19.0) * np.cos(yy / 23.0)
    g = 110 + 110 * sky + 25 * np.sin((xx + yy) / 29.0)
    b = 150 + 85 * sky + 20 * np.cos(xx / 17.0)
    arr = np.stack([r, g, b], axis=-1)
    # 地面网格与障碍纹理
    ground = yy > height * 0.55
    checker = (((xx // 28).astype(int) + (yy // 28).astype(int)) % 2) == 0
    arr[ground & checker] = [95, 115, 85]
    arr[ground & (~checker)] = [72, 92, 68]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _draw_scene_objects(frame: Image.Image, t_norm: float, frame_idx: int) -> Image.Image:
    """在镜头画面上叠加一个移动的亮橙红色机器狗/信标目标与小型路标，便于人眼和 VQA 观察时序变化。"""
    img = frame.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size

    # 模拟一个沿场景自左向右缓慢移动的橙红色目标箱（如急救箱/小车），带白色十字标志
    box_w, box_h = max(24, w // 11), max(18, h // 9)
    cx = int(w * (0.18 + 0.62 * t_norm))
    cy = int(h * (0.64 + 0.06 * math.sin(t_norm * math.pi * 2.0)))
    x0, y0 = cx - box_w // 2, cy - box_h // 2
    x1, y1 = cx + box_w // 2, cy + box_h // 2

    # 阴影
    draw.ellipse([x0 - 4, y1 - 3, x1 + 4, y1 + 7], fill=(25, 30, 35))
    # 亮红橙箱体
    draw.rectangle([x0, y0, x1, y1], fill=(220, 52, 38), outline=(245, 245, 245), width=2)
    # 白色十字（高对比细结构，专门检验 VQGAN 重建清晰度）
    bar = max(2, box_h // 5)
    draw.rectangle([cx - bar // 2, y0 + 4, cx + bar // 2, y1 - 4], fill=(250, 250, 250))
    draw.rectangle([x0 + 6, cy - bar // 2, x1 - 6, cy + bar // 2], fill=(250, 250, 250))

    # 左侧固定黄色警示柱（随镜头摇移自然向左移出画面）
    pole_x = int(w * (0.36 - 0.22 * t_norm))
    if 8 < pole_x < w - 8:
        draw.rectangle([pole_x - 4, int(h * 0.42), pole_x + 4, int(h * 0.80)], fill=(235, 190, 35), outline=(40, 40, 40), width=1)
        draw.rectangle([pole_x - 4, int(h * 0.50), pole_x + 4, int(h * 0.56)], fill=(30, 30, 30))
        draw.rectangle([pole_x - 4, int(h * 0.64), pole_x + 4, int(h * 0.70)], fill=(30, 30, 30))

    # 右上角微型时间戳角标（验证帧序号与时间顺序）
    font = ImageFont.load_default()
    draw.rectangle([w - 64, 4, w - 4, 20], fill=(15, 20, 28))
    draw.text((w - 58, 7), f"F{frame_idx:02d}", fill=(240, 245, 255), font=font)
    return img


def _encode_frames_to_mp4(frames: list[Image.Image], out_mp4: Path, fps: int, crf: int = 23) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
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
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    raw = b"".join(f.convert("RGB").tobytes() for f in frames)
    subprocess.run(cmd, input=raw, check=True)


def generate_patrol_clips(out_dir: Path, bg_path: Path | None = None) -> tuple[Path, Path]:
    """生成 512x288@12fps 源视频与 256x144@4fps 同口径 H.264 对照视频。"""
    canvas = _load_or_build_canvas(1280, 720, bg_path)
    cw, ch = canvas.size
    crop_w, crop_h = 800, 450  # 16:9 视角窗口在 1280x720 大图上平滑向右平移

    fps_src = 12
    duration_sec = 4
    num_frames = fps_src * duration_sec  # 48 frames
    src_frames: list[Image.Image] = []

    for i in range(num_frames):
        t_norm = i / max(1, num_frames - 1)
        x0 = int((cw - crop_w) * (0.10 + 0.75 * t_norm))
        y0 = int((ch - crop_h) * (0.45 + 0.08 * math.sin(t_norm * math.pi)))
        cropped = canvas.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize((512, 288), Image.Resampling.BICUBIC)
        src_frames.append(_draw_scene_objects(cropped, t_norm, i))

    src_mp4 = out_dir / "sample_patrol_512x288_12fps.mp4"
    _encode_frames_to_mp4(src_frames, src_mp4, fps=fps_src, crf=23)

    # 同口径对照：每 3 帧抽 1 帧（4 fps，共 16 帧），缩放到 256x144 再用 H.264 编码
    sampled_4fps = [
        src_frames[i].resize((256, 144), Image.Resampling.BICUBIC)
        for i in range(0, num_frames, 3)
    ]
    fair_mp4 = out_dir / "sample_patrol_256x144_4fps.mp4"
    _encode_frames_to_mp4(sampled_4fps, fair_mp4, fps=4, crf=23)
    return src_mp4, fair_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "sample_videos")
    parser.add_argument("--bg", type=Path, default=None, help="可选自定义自然场景底图路径")
    args = parser.parse_args()
    src_mp4, fair_mp4 = generate_patrol_clips(args.out_dir, args.bg)
    print(f"生成源视频: {src_mp4} ({src_mp4.stat().st_size} B)")
    print(f"生成同口径 H.264 对照视频: {fair_mp4} ({fair_mp4.stat().st_size} B)")


if __name__ == "__main__":
    main()
