"""BAAI/Emu3-VisionTokenizer 的本地单图编解码。"""

import hashlib
import os
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[3] / ".venv" / "Emu3-VisionTokenizer"
FILES = {
    "config.json": "6717e1bd03d980c6b5e88aa0a47a557d193b0c33afbdb9d24e53a92593ee7473",
    "configuration_emu3visionvq.py": "e4a9c0ee78c5196219a5ab89223ba82d2d20844687d19f877b261e5026ef4c11",
    "image_processing_emu3visionvq.py": "506392861a6842fa3c9a0bb320b3be0228309c93a1f3b45e4aa2caf501141ea4",
    "modeling_emu3visionvq.py": "07558b036f40ec751de174487b15fe5c03823ba2edf29449bfa29be6f7f01afc",
    "preprocessor_config.json": "98a019cd8820290dbdc53e7366f7e447ee55d085824b63fdb68b2d642dd9edbf",
    "model.safetensors": "89536431c69b08b10b449ec309f52dcea22f14b7647317f30f5715273392bbf1",
}


def verify_file(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}，请先运行 python -m examples.setup_emu3")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"文件校验失败：{path}")


def resize_frame_aligned(image, long_edge: int = 256):
    """图像和视频帧共享 RGB 转换与网格对齐。"""
    from PIL import Image

    if not (64 <= long_edge <= 512) or (long_edge % 8 != 0):
        raise ValueError("long_edge 必须是 64 到 512 之间的 8 的倍数")
    rgb = image.convert("RGB")
    scale = long_edge / max(rgb.size)
    target_size = tuple(max(8, round(side * scale / 8) * 8) for side in rgb.size)
    if rgb.size == target_size:
        return rgb
    return rgb.resize(target_size, Image.Resampling.BICUBIC)


class VisionBackend:
    """图像和视频共用的模型加载及校验逻辑。"""

    def __init__(self, device="auto", model_dir=MODEL_DIR):
        for name, digest in FILES.items():
            verify_file(model_dir / name, digest)
        os.environ.setdefault("HF_MODULES_CACHE", str(model_dir.parent / "hf_modules"))
        import torch
        from transformers import AutoImageProcessor, AutoModel

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_str = device
        options = dict(trust_remote_code=True, local_files_only=True)
        self.processor = AutoImageProcessor.from_pretrained(str(model_dir), use_fast=False, **options)
        self.model = AutoModel.from_pretrained(str(model_dir), **options).eval().to(device)


class VisionCodec(VisionBackend):
    def encode(self, path, long_edge=256):
        import torch
        from PIL import Image, ImageOps

        with Image.open(path) as source:
            image = resize_frame_aligned(ImageOps.exif_transpose(source), long_edge)
        pixels = self.processor(image, do_resize=False, return_tensors="pt").pixel_values
        with torch.inference_mode():
            codes = self.model.encode(pixels.to(self.model.device))
        return codes[0].cpu().tolist()

    def decode(self, grid):
        import torch

        codes = torch.tensor([grid], dtype=torch.long, device=self.model.device)
        with torch.inference_mode():
            pixels = self.model.decode(codes).cpu()
        return self.processor.postprocess(pixels, return_tensors="PIL.Image.Image").pixel_values[0]
