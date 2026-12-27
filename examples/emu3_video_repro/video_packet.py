"""兼容旧实验脚本的 EV01 导入路径。"""

from src.common.protocol.video_packet import (
    CHECKSUM, CODEBOOK_SIZE, HEADER, MAGIC, MAX_SIDE, MODE_CLIP_3D_INDEP,
    MODE_FRAME_2D, MODE_NAMES, MODE_SEQ_3D_CAUSAL, TEXT_LEN, UNIT_META,
    VALID_MODES, VideoPacket, VideoTokenUnit, byte_breakdown, pack, unpack,
)

__all__ = [
    "CHECKSUM", "CODEBOOK_SIZE", "HEADER", "MAGIC", "MAX_SIDE", "MODE_CLIP_3D_INDEP",
    "MODE_FRAME_2D", "MODE_NAMES", "MODE_SEQ_3D_CAUSAL", "TEXT_LEN", "UNIT_META",
    "VALID_MODES", "VideoPacket", "VideoTokenUnit", "byte_breakdown", "pack", "unpack",
]
