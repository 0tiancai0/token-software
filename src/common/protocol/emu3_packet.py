"""图文实验包 ET01。文本沿用 v3，视觉部分为逐行排列的 VQ 码本索引。"""

import struct
import zlib
from dataclasses import dataclass

from . import emu3_tokens as text

MAGIC = b"ET01"
HEADER = struct.Struct(">4sIHH")
CHECKSUM = struct.Struct(">I")
MAX_SIDE = 64
CODEBOOK_SIZE = 32768


@dataclass
class Packet:
    task_id: int
    text_ids: list[int]
    grid: list[list[int]]


def _check_shape(rows, cols):
    if bool(rows) != bool(cols) or max(rows, cols) > MAX_SIDE:
        raise ValueError("视觉网格尺寸无效")


def pack(packet: Packet) -> bytes:
    if type(packet.task_id) is not int or not 0 <= packet.task_id < 2**32:
        raise ValueError("任务 ID 必须是 32 位无符号整数")
    rows = len(packet.grid)
    cols = len(packet.grid[0]) if rows else 0
    _check_shape(rows, cols)
    if not rows and not packet.text_ids:
        raise ValueError("图像与文本不能同时为空")
    if any(len(row) != cols for row in packet.grid):
        raise ValueError("视觉网格每行长度必须相等")
    codes = [i for row in packet.grid for i in row]
    if any(type(i) is not int or not 0 <= i < CODEBOOK_SIZE for i in codes):
        raise ValueError("视觉 ID 超出 Emu3 码本范围")
    data = HEADER.pack(MAGIC, packet.task_id, rows, cols)
    data += struct.pack(f">{len(codes)}H", *codes)
    data += text.pack_ids(packet.text_ids)
    return data + CHECKSUM.pack(zlib.crc32(data))


def unpack(data: bytes) -> Packet:
    if len(data) < HEADER.size + CHECKSUM.size + 3:
        raise ValueError("图文包不完整")
    body, checksum = data[:-CHECKSUM.size], data[-CHECKSUM.size:]
    if CHECKSUM.pack(zlib.crc32(body)) != checksum:
        raise ValueError("CRC32 校验失败")
    magic, task_id, rows, cols = HEADER.unpack_from(body)
    if magic != MAGIC:
        raise ValueError("图文包版本不匹配")
    _check_shape(rows, cols)
    count = rows * cols
    offset = HEADER.size + 2 * count
    if offset > len(body):
        raise ValueError("视觉载荷不完整")
    codes = struct.unpack_from(f">{count}H", body, HEADER.size)
    if any(i >= CODEBOOK_SIZE for i in codes):
        raise ValueError("视觉 ID 超出 Emu3 码本范围")
    grid = [list(codes[r * cols:(r + 1) * cols]) for r in range(rows)]
    ids = text.unpack_ids(body[offset:])
    if not grid and not ids:
        raise ValueError("图像与文本不能同时为空")
    return Packet(task_id, ids, grid)
