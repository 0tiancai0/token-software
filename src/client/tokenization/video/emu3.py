"""BAAI/Emu3-VisionTokenizer 的视频编解码封装（方式 A 逐帧 2D + 方式 B 原生 3D 时空压缩）。

关键原理（可对照 .venv/Emu3-VisionTokenizer/modeling_emu3visionvq.py 阅读）：
- Emu3-VisionTokenizer 是时空离散 VQ-VAE：空间 8× 降采样，时间 4× 降采样，共享码本大小 32768。
- 当传入 4D 张量 (B, C, H, W) 时（方式 A 逐帧编码），模型内部会把单帧沿时间维复制 4 份再压成 1 个网格；
  解码时从该网格生成 4 帧并取第 0 帧。每帧完全独立，丢帧不连锁。
- 当传入 5D 张量 (B, T, C, H, W) 且 T 是 4 的倍数时（方式 B 时空联合编码）：
  * 方式 B1（独立 4 帧切片）：把每连续 4 帧作为一组 (1, 4, C, H, W) 编码为 1 个 (H/8 × W/8) 网格。
    Token 总量降为方式 A 的 1/4，且不同切片之间彼此独立，弱网下丢失某切片不会拖垮后续切片。
  * 方式 B2（连续因果 3D 序列）：把整段 T 帧一次送入 (1, T, C, H, W) 编码为 (T/4, H/8, W/8)。
    利用了跨切片的因果 3D 卷积上下文，但后续切片在解码时依赖前面切片的历史状态。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.client.tokenization.emu3_vision import MODEL_DIR, VisionBackend, resize_frame_aligned


@dataclass
class CodecTiming:
    encode_ms: float
    decode_ms: float
    peak_vram_mb: float


class Emu3VideoCodec(VisionBackend):
    """离线加载 Emu3-VisionTokenizer，支持方式 A（2D 逐帧）与方式 B（3D 时空）编解码。"""

    def __init__(self, device: str = "auto", model_dir: Path = MODEL_DIR) -> None:
        super().__init__(device, model_dir)
        self.temporal_factor: int = int(self.model.config.temporal_downsample_factor)
        self.spatial_factor: int = int(self.model.spatial_scale_factor)
        self.codebook_size: int = int(self.model.config.codebook_size)

    def _sync(self) -> None:
        import torch

        if self.model.device.type == "cuda":
            torch.cuda.synchronize()

    def _reset_vram(self) -> None:
        import torch

        if self.model.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def _peak_vram_mb(self) -> float:
        import torch

        if self.model.device.type == "cuda":
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
        return 0.0

    def _preprocess_frames(self, frames: list[Image.Image], long_edge: int):
        aligned = [resize_frame_aligned(f, long_edge) for f in frames]
        pixels = self.processor(aligned, do_resize=False, return_tensors="pt").pixel_values
        return aligned, pixels  # pixels shape: (N, 3, H, W)

    def _postprocess_batch(self, tensor_4d) -> list[Image.Image]:
        """将 (N, 3, H, W) 重建张量逐帧后处理为 PIL.Image 列表。"""
        out: list[Image.Image] = []
        cpu_tensor = tensor_4d.detach().float().cpu()
        for i in range(cpu_tensor.shape[0]):
            img = self.processor.postprocess(cpu_tensor[i : i + 1], return_tensors="PIL.Image.Image").pixel_values[0]
            out.append(img)
        return out

    def run_frame_2d(self, frames: list[Image.Image], long_edge: int = 256):
        """方式 A：逐帧独立 2D 编码与解码。每帧输出 1 个 (H/8 × W/8) 离散码本网格。"""
        import torch

        aligned, pixels = self._preprocess_frames(frames, long_edge)
        self._reset_vram()

        grids: list[list[list[int]]] = []
        self._sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(pixels.shape[0]):
                x = pixels[i : i + 1].to(self.model.device)  # (1, 3, H, W) -> 模型内按 4 帧静图处理
                code = self.model.encode(x)                  # (1, H/8, W/8)
                grids.append(code[0].cpu().tolist())
        self._sync()
        t1 = time.perf_counter()

        recon_frames: list[Image.Image] = []
        with torch.inference_mode():
            for grid in grids:
                c = torch.tensor([grid], dtype=torch.long, device=self.model.device)  # (1, H/8, W/8)
                rec = self.model.decode(c)  # (1, 3, H, W)
                recon_frames.extend(self._postprocess_batch(rec))
        self._sync()
        t2 = time.perf_counter()

        timing = CodecTiming(
            encode_ms=(t1 - t0) * 1000.0,
            decode_ms=(t2 - t1) * 1000.0,
            peak_vram_mb=self._peak_vram_mb(),
        )
        return aligned, grids, recon_frames, timing

    def run_clip_3d_indep(self, frames: list[Image.Image], long_edge: int = 256):
        """方式 B1：按每 4 帧切分独立时空片段，逐片段 3D 编码与解码（片段间零依赖）。"""
        import torch

        tf = self.temporal_factor
        if len(frames) == 0 or len(frames) % tf != 0:
            raise ValueError(f"方式 B1 要求帧数必须是 temporal_downsample_factor={tf} 的正整数倍，实际为 {len(frames)}")

        aligned, pixels = self._preprocess_frames(frames, long_edge)
        num_clips = len(frames) // tf
        self._reset_vram()

        grids: list[list[list[int]]] = []
        self._sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for c_idx in range(num_clips):
                clip = pixels[c_idx * tf : (c_idx + 1) * tf].unsqueeze(0).to(self.model.device)  # (1, 4, 3, H, W)
                code = self.model.encode(clip)  # (1, 1, H/8, W/8)
                grids.append(code[0, 0].cpu().tolist())
        self._sync()
        t1 = time.perf_counter()

        recon_frames: list[Image.Image] = []
        with torch.inference_mode():
            for grid in grids:
                c = torch.tensor([[grid]], dtype=torch.long, device=self.model.device)  # (1, 1, H/8, W/8)
                rec = self.model.decode(c)  # (1, 4, 3, H, W)
                recon_frames.extend(self._postprocess_batch(rec[0]))
        self._sync()
        t2 = time.perf_counter()

        timing = CodecTiming(
            encode_ms=(t1 - t0) * 1000.0,
            decode_ms=(t2 - t1) * 1000.0,
            peak_vram_mb=self._peak_vram_mb(),
        )
        return aligned, grids, recon_frames, timing

    def run_seq_3d_causal(self, frames: list[Image.Image], long_edge: int = 256):
        """方式 B2：整段 T 帧连续因果 3D 编码与解码（观察跨切片时序上下文对重建质量的影响）。"""
        import torch

        tf = self.temporal_factor
        if len(frames) == 0 or len(frames) % tf != 0:
            raise ValueError(f"方式 B2 要求帧数必须是 temporal_downsample_factor={tf} 的正整数倍，实际为 {len(frames)}")

        aligned, pixels = self._preprocess_frames(frames, long_edge)
        self._reset_vram()

        self._sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            seq = pixels.unsqueeze(0).to(self.model.device)  # (1, T, 3, H, W)
            codes = self.model.encode(seq)                   # (1, T/4, H/8, W/8)
            grids = [codes[0, k].cpu().tolist() for k in range(codes.shape[1])]
        self._sync()
        t1 = time.perf_counter()

        with torch.inference_mode():
            c = torch.tensor([grids], dtype=torch.long, device=self.model.device)  # (1, T/4, H/8, W/8)
            rec = self.model.decode(c)  # (1, T, 3, H, W)
            recon_frames = self._postprocess_batch(rec[0])
        self._sync()
        t2 = time.perf_counter()

        timing = CodecTiming(
            encode_ms=(t1 - t0) * 1000.0,
            decode_ms=(t2 - t1) * 1000.0,
            peak_vram_mb=self._peak_vram_mb(),
        )
        return aligned, grids, recon_frames, timing
