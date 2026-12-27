"""使用各自的接收端解包器检查整包，不加载模型，不打印任务原文。"""

from src.common.protocol import emu3_packet, video_packet
from src.common.protocol.emu3_tokens import ID_BYTES


def describe(data: bytes) -> dict:
    magic = data[:4]
    if magic == emu3_packet.MAGIC:
        packet = emu3_packet.unpack(data)
        rows = len(packet.grid)
        cols = len(packet.grid[0]) if rows else 0
        return {
            "format": "ET01",
            "task_id": packet.task_id,
            "packet_bytes": len(data),
            "text_tokens": len(packet.text_ids),
            "text_id_bytes": len(packet.text_ids) * ID_BYTES,
            "grid": [rows, cols],
            "visual_tokens": rows * cols,
            "visual_id_bytes": 2 * rows * cols,
        }
    if magic == video_packet.MAGIC:
        packet = video_packet.unpack(data)
        first, last = packet.units[0], packet.units[-1]
        return {
            "format": "EV01",
            "task_id": packet.task_id,
            "packet_bytes": len(data),
            "mode": video_packet.MODE_NAMES[packet.mode],
            "units": len(packet.units),
            "frames": [first.start_frame_idx, last.end_frame_idx],
            "time_ms": [first.start_ts_ms, last.end_ts_ms],
            "grid": [len(first.grid), len(first.grid[0])],
            "visual_tokens": video_packet.byte_breakdown(packet)["total_tokens"],
            "question_utf8_bytes": len(packet.question.encode("utf-8")),
        }
    raise ValueError("只支持 ET01 图文整包和 EV01 视频整包")
