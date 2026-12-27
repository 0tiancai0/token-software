"""Emu3-Chat 普通文本通道。模型控制标记按字面文本处理。"""

import base64
import hashlib
import unicodedata
from pathlib import Path

from .text_tokens import pack_payload, unpack_payload

VERSION = 3
ID_BYTES = 3
VOCAB_SIZE = 151643
VOCAB_PATH = Path(__file__).resolve().parents[3] / ".venv" / "emu3.tiktoken"
SHA256 = "b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186"
# BAAI/Emu3-Chat 的 tokenization_emu3.py 中的普通文本切分规则
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def load_tokenizer(path=VOCAB_PATH):
    import tiktoken

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Emu3 词表校验失败，请检查 emu3.tiktoken")
    ranks = {}
    for line in data.splitlines():
        if line:
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
    return tiktoken.Encoding("Emu3", pat_str=PATTERN, mergeable_ranks=ranks,
                             special_tokens={}, explicit_n_vocab=VOCAB_SIZE)


def encode(text, tokenizer):
    return tokenizer.encode_ordinary(unicodedata.normalize("NFC", text))


def _validate(ids):
    if any(type(i) is not int or not 0 <= i < VOCAB_SIZE for i in ids):
        raise ValueError("无效的 Emu3 普通文本词元 ID")


def decode(ids, tokenizer):
    _validate(ids)
    return tokenizer.decode(ids, errors="strict")


def pack_ids(ids):
    if len(ids) > 65535 // ID_BYTES:
        raise ValueError("Emu3 词元序列过长")
    _validate(ids)
    return pack_payload(VERSION, b"".join(i.to_bytes(ID_BYTES, "big") for i in ids))


def unpack_ids(packet):
    data = unpack_payload(packet, VERSION)
    if len(data) % ID_BYTES:
        raise ValueError("Emu3 载荷长度必须是 3 的倍数")
    ids = [int.from_bytes(data[i:i + ID_BYTES], "big")
           for i in range(0, len(data), ID_BYTES)]
    _validate(ids)
    return ids
