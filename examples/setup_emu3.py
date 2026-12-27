"""按需下载 Emu3 普通文本词表和视觉分词器，校验后再写入目标位置。"""

import argparse
import shutil
from tempfile import NamedTemporaryFile
from pathlib import Path
from urllib.request import urlopen

from src.client.tokenization.emu3_vision import FILES, MODEL_DIR, verify_file
from src.common.protocol import emu3_tokens as text


def fetch(repo, path, digest, source):
    if path.exists():
        verify_file(path, digest)
        print("已校验", path.name)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    if source == "modelscope":
        url = f"https://modelscope.cn/models/BAAI/{repo}/resolve/master/{path.name}"
    else:
        url = f"https://huggingface.co/BAAI/{repo}/resolve/main/{path.name}"
    print("下载", url, flush=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with urlopen(url, timeout=120) as response, tmp.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        verify_file(tmp, digest)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["modelscope", "huggingface"], default="modelscope")
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    fetch("Emu3-Chat", text.VOCAB_PATH, text.SHA256, args.source)
    if not args.text_only:
        for name, digest in FILES.items():
            fetch("Emu3-VisionTokenizer", MODEL_DIR / name, digest, args.source)
