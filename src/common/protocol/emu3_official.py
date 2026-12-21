"""加载已核验的 BAAI/Emu3-Chat 官方分词器，不下载模型权重。"""

import hashlib
import os

from . import emu3_tokens


MODEL_DIR = emu3_tokens.VOCAB_PATH.parent / "Emu3-Chat"
FILES = {
    "emu3.tiktoken": emu3_tokens.SHA256,
    "emu3_vision_tokens.txt": "9113d8c4fe12bc294103df9d46dd28f5c9a1b2f897a20c09f4fd07432b8bdba4",
    "special_tokens_map.json": "fea8d5dbfca581e0e7abee6cf844d5000f9b8efe21168fd2c3284a90ab7efc72",
    "tokenization_emu3.py": "eeca8e95d2aa9cb2a905a13ced92c3ead1c1faf5b44e4724257879178d883c2c",
    "tokenizer_config.json": "a05ad31c77abb65f2ddc34d093407c48c3be0f3aef8c15a4c580dfaa7127db0b",
}


def load_tokenizer():
    for name, digest in FILES.items():
        path = MODEL_DIR / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"官方分词器文件缺失或校验失败：{path}，请按 README 重新配置")

    os.environ.setdefault("HF_MODULES_CACHE", str(MODEL_DIR.parent / "hf_modules"))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(MODEL_DIR), local_files_only=True, trust_remote_code=True,
        use_fast=False, padding_side="left",
    )


def encode(text, tokenizer):
    return tokenizer.encode(text, add_special_tokens=False)


def decode(ids, tokenizer):
    return tokenizer.decode(ids, skip_special_tokens=False, errors="strict")
