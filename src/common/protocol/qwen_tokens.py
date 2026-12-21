"""Qwen3-VL-2B-Instruct 文本词元。收发双方使用同一份 tokenizer.json。"""

import hashlib
from pathlib import Path
from typing import List, Sequence

from tokenizers import Tokenizer

from .text_tokens import pack_payload, unpack_payload


VERSION = 2
ID_BYTES = 3
MAX_TOKEN_ID = 151668  # 固定词表含附加词元，编号从 0 连续排列
TOKENIZER_PATH = Path(__file__).resolve().parents[3] / ".venv" / "qwen3-vl-2b.json"
TOKENIZER_SHA256 = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"


def load_tokenizer(path: Path = TOKENIZER_PATH) -> Tokenizer:
    """启动时加载一次，防止两端使用不同词表却把同一个 ID 解成不同的词。"""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("分词器文件与第 2 版协议不匹配，请检查 tokenizer.json")
    return Tokenizer.from_buffer(data)


def pack_ids(ids: Sequence[int]) -> bytes:
    """将完整序列打包，每个 ID 占 3 个大端字节。"""
    if len(ids) > 65535 // ID_BYTES:
        raise ValueError("词元序列超过单条消息的长度限制")
    payload = bytearray()
    for token_id in ids:
        if not 0 <= token_id <= MAX_TOKEN_ID:
            raise ValueError(f"无效的 Qwen 词元 ID：{token_id}")
        payload.extend(token_id.to_bytes(ID_BYTES, "big"))
    return pack_payload(VERSION, bytes(payload))


def unpack_ids(packet: bytes) -> List[int]:
    """从消息中取回 ID，后续可以交给解码器或匹配的推理模块。"""
    payload = unpack_payload(packet, VERSION)
    if len(payload) % ID_BYTES:
        raise ValueError("Qwen 词元载荷长度必须是 3 的倍数")
    ids = []
    for offset in range(0, len(payload), ID_BYTES):
        token_id = int.from_bytes(payload[offset:offset + ID_BYTES], "big")
        if token_id > MAX_TOKEN_ID:
            raise ValueError(f"无效的 Qwen 词元 ID：{token_id}")
        ids.append(token_id)
    return ids
