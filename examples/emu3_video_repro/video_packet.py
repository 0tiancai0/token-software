"""视频实验二进制包 EV01（阶段一：方式 A 逐帧 2D vs 方式 B 4 帧 3D 时空编码）。

设计目标：
1. 与仓库 feat/emu3-image-text 分支的 ET01 单图包保持同一套离散视觉码本约束（0..32767，大端 uint16，CRC32 校验）。
2. 按 TOK-13 / TOK-9 要求，显式携带帧号（start_frame_idx / end_frame_idx）与时间戳（start_ts_ms / end_ts_ms），
   确保接收端拿到的每一组 Token 都能精确回溯到原始视频的时间点或时间片段。
3. 清晰拆出「包头 / 时间元数据 / 视觉 Token 载荷 / 问题文本 / 校验」各自的字节数，便于与 H.264 MP4 做公平对照。

二进制格式（大端序）：
- Header (18 B):
    magic (4B "EV01")
    task_id (4B uint32)
    mode (1B uint8: 1=frame_2d, 2=clip_3d_indep, 3=seq_3d_causal)
    temporal_factor (1B uint8: 方式 A 为 1，方式 B 为 4)
    rows (2B uint16: 空间网格行数 H/8)
    cols (2B uint16: 空间网格列数 W/8)
    num_units (2B uint16: 单元数，方式 A 为帧数 N，方式 B 为 4 帧切片数 N/4)
    sample_fps_x100 (2B uint16: 抽帧帧率 × 100，例如 4.00 fps 存为 400)
- Units (每个单元 18 B 元数据 + 2 * rows * cols B 视觉码本 ID):
    unit_idx (2B uint16)
    start_frame_idx (4B uint32)
    end_frame_idx (4B uint32)
    start_ts_ms (4B uint32)
    end_ts_ms (4B uint32)
    visual_codes (rows * cols 个 uint16，范围 0..32767，按行优先排列)
- Question UTF-8 (2 B 长度 + 文本字节，可为 0 字节表示无文本问题)
- Checksum (4 B CRC32，覆盖前述所有字节)
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

MAGIC = b"EV01"
MODE_FRAME_2D = 1
MODE_CLIP_3D_INDEP = 2
MODE_SEQ_3D_CAUSAL = 3
VALID_MODES = {MODE_FRAME_2D, MODE_CLIP_3D_INDEP, MODE_SEQ_3D_CAUSAL}
MODE_NAMES = {
    MODE_FRAME_2D: "frame_2d",
    MODE_CLIP_3D_INDEP: "clip_3d_indep",
    MODE_SEQ_3D_CAUSAL: "seq_3d_causal",
}

CODEBOOK_SIZE = 32768
MAX_SIDE = 64  # 与 ET01 保持一致（最大支持长边 512 px -> 64 网格）

HEADER = struct.Struct(">4sIBBHHHH")  # 18 bytes
UNIT_META = struct.Struct(">HIIII")    # 18 bytes
TEXT_LEN = struct.Struct(">H")         # 2 bytes
CHECKSUM = struct.Struct(">I")         # 4 bytes


@dataclass(frozen=True)
class VideoTokenUnit:
    """单个视频 Token 单元：方式 A 对应 1 帧，方式 B 对应连续 4 帧的一个时空切片。"""

    unit_idx: int
    start_frame_idx: int
    end_frame_idx: int
    start_ts_ms: int
    end_ts_ms: int
    grid: list[list[int]]


@dataclass(frozen=True)
class VideoPacket:
    """完整 EV01 视频实验包。"""

    task_id: int
    mode: int
    temporal_factor: int
    sample_fps_x100: int
    units: list[VideoTokenUnit]
    question: str = ""


def _check_uint(val: int, bits: int, name: str) -> None:
    if type(val) is not int or not (0 <= val < (1 << bits)):
        raise ValueError(f"{name} 必须是 {bits} 位无符号整数，实际为 {val!r}")


def pack(packet: VideoPacket) -> bytes:
    """将 VideoPacket 序列化为 EV01 紧凑二进制字节流。"""
    _check_uint(packet.task_id, 32, "task_id")
    if packet.mode not in VALID_MODES:
        raise ValueError(f"不支持的视频编码模式: {packet.mode}")
    expected_tf = 1 if packet.mode == MODE_FRAME_2D else 4
    if packet.temporal_factor != expected_tf:
        raise ValueError(f"模式 {packet.mode} 的 temporal_factor 应为 {expected_tf}，实际为 {packet.temporal_factor}")
    _check_uint(packet.sample_fps_x100, 16, "sample_fps_x100")
    if not packet.units or len(packet.units) > 65535:
        raise ValueError("units 不能为空且不能超过 65535")

    first_grid = packet.units[0].grid
    rows = len(first_grid)
    cols = len(first_grid[0]) if rows else 0
    if rows == 0 or cols == 0 or max(rows, cols) > MAX_SIDE:
        raise ValueError(f"视觉网格尺寸无效: {rows}x{cols}")

    chunks = [
        HEADER.pack(
            MAGIC,
            packet.task_id,
            packet.mode,
            packet.temporal_factor,
            rows,
            cols,
            len(packet.units),
            packet.sample_fps_x100,
        )
    ]

    prev_start_frame = -1
    for expected_idx, unit in enumerate(packet.units):
        if unit.unit_idx != expected_idx:
            raise ValueError(f"unit_idx 必须从 0 连续递增，期望 {expected_idx}，实际 {unit.unit_idx}")
        _check_uint(unit.unit_idx, 16, "unit_idx")
        _check_uint(unit.start_frame_idx, 32, "start_frame_idx")
        _check_uint(unit.end_frame_idx, 32, "end_frame_idx")
        _check_uint(unit.start_ts_ms, 32, "start_ts_ms")
        _check_uint(unit.end_ts_ms, 32, "end_ts_ms")
        if unit.end_frame_idx < unit.start_frame_idx or unit.end_ts_ms < unit.start_ts_ms:
            raise ValueError(f"单元 {unit.unit_idx} 的结束帧号或时间戳小于起始值")
        if unit.start_frame_idx <= prev_start_frame:
            raise ValueError(f"单元 {unit.unit_idx} 的 start_frame_idx 必须严格递增")
        prev_start_frame = unit.start_frame_idx

        if len(unit.grid) != rows or any(len(r) != cols for r in unit.grid):
            raise ValueError(f"单元 {unit.unit_idx} 的网格尺寸与首个单元不一致")
        codes = [c for r in unit.grid for c in r]
        if any(type(c) is not int or not (0 <= c < CODEBOOK_SIZE) for c in codes):
            raise ValueError(f"单元 {unit.unit_idx} 存在超出 Emu3 码本范围 [0, {CODEBOOK_SIZE - 1}] 的 Token ID")

        chunks.append(
            UNIT_META.pack(
                unit.unit_idx,
                unit.start_frame_idx,
                unit.end_frame_idx,
                unit.start_ts_ms,
                unit.end_ts_ms,
            )
        )
        chunks.append(struct.pack(f">{len(codes)}H", *codes))

    q_bytes = packet.question.encode("utf-8")
    if len(q_bytes) > 65535:
        raise ValueError("问题文本过长（超过 65535 字节）")
    chunks.append(TEXT_LEN.pack(len(q_bytes)))
    if q_bytes:
        chunks.append(q_bytes)

    body = b"".join(chunks)
    return body + CHECKSUM.pack(zlib.crc32(body) & 0xFFFFFFFF)


def unpack(data: bytes) -> VideoPacket:
    """校验并反序列化 EV01 字节流为 VideoPacket。"""
    min_len = HEADER.size + TEXT_LEN.size + CHECKSUM.size
    if len(data) < min_len:
        raise ValueError("EV01 数据包不完整")

    body, checksum = data[:-CHECKSUM.size], data[-CHECKSUM.size:]
    expected_crc = CHECKSUM.pack(zlib.crc32(body) & 0xFFFFFFFF)
    if checksum != expected_crc:
        raise ValueError("EV01 CRC32 校验失败")

    magic, task_id, mode, temporal_factor, rows, cols, num_units, sample_fps_x100 = HEADER.unpack_from(body, 0)
    if magic != MAGIC:
        raise ValueError(f"EV01 魔数不匹配: {magic!r}")
    if mode not in VALID_MODES:
        raise ValueError(f"不支持的视频编码模式: {mode}")
    expected_tf = 1 if mode == MODE_FRAME_2D else 4
    if temporal_factor != expected_tf:
        raise ValueError(f"temporal_factor 与模式不匹配: mode={mode}, tf={temporal_factor}")
    if rows == 0 or cols == 0 or max(rows, cols) > MAX_SIDE:
        raise ValueError(f"视觉网格尺寸无效: {rows}x{cols}")
    if num_units == 0:
        raise ValueError("units 不能为空")

    offset = HEADER.size
    count = rows * cols
    unit_payload_bytes = count * 2
    units: list[VideoTokenUnit] = []
    prev_start_frame = -1

    for expected_idx in range(num_units):
        if offset + UNIT_META.size + unit_payload_bytes > len(body):
            raise ValueError(f"单元 {expected_idx} 视觉载荷不完整")
        unit_idx, start_f, end_f, start_ts, end_ts = UNIT_META.unpack_from(body, offset)
        offset += UNIT_META.size
        if unit_idx != expected_idx:
            raise ValueError(f"unit_idx 不连续: 期望 {expected_idx}，实际 {unit_idx}")
        if end_f < start_f or end_ts < start_ts:
            raise ValueError(f"单元 {unit_idx} 时间范围无效")
        if start_f <= prev_start_frame:
            raise ValueError(f"单元 {unit_idx} 帧号未严格递增")
        prev_start_frame = start_f

        codes = struct.unpack_from(f">{count}H", body, offset)
        offset += unit_payload_bytes
        if any(c >= CODEBOOK_SIZE for c in codes):
            raise ValueError(f"单元 {unit_idx} 视觉 ID 超出码本范围")
        grid = [list(codes[r * cols : (r + 1) * cols]) for r in range(rows)]
        units.append(VideoTokenUnit(unit_idx, start_f, end_f, start_ts, end_ts, grid))

    if offset + TEXT_LEN.size > len(body):
        raise ValueError("缺少问题文本长度字段")
    (q_len,) = TEXT_LEN.unpack_from(body, offset)
    offset += TEXT_LEN.size
    if offset + q_len != len(body):
        raise ValueError("问题文本长度与包尾不匹配（存在截断或多余字节）")
    question = body[offset : offset + q_len].decode("utf-8")

    return VideoPacket(
        task_id=task_id,
        mode=mode,
        temporal_factor=temporal_factor,
        sample_fps_x100=sample_fps_x100,
        units=units,
        question=question,
    )


def byte_breakdown(packet: VideoPacket) -> dict[str, int]:
    """统计 EV01 包内各组成部分的精确字节开销。"""
    num_units = len(packet.units)
    rows = len(packet.units[0].grid)
    cols = len(packet.units[0].grid[0])
    header_bytes = HEADER.size
    unit_meta_bytes = num_units * UNIT_META.size
    token_payload_bytes = num_units * rows * cols * 2
    text_bytes = TEXT_LEN.size + len(packet.question.encode("utf-8"))
    checksum_bytes = CHECKSUM.size
    total_bytes = header_bytes + unit_meta_bytes + token_payload_bytes + text_bytes + checksum_bytes
    return {
        "header_bytes": header_bytes,
        "unit_meta_bytes": unit_meta_bytes,
        "token_payload_bytes": token_payload_bytes,
        "text_bytes": text_bytes,
        "checksum_bytes": checksum_bytes,
        "total_bytes": total_bytes,
        "total_tokens": num_units * rows * cols,
        "tokens_per_unit": rows * cols,
    }
