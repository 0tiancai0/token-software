"""EV01 视频实验包的单元测试（纯标准库，可离线快速回归）。"""

import struct
import unittest
import zlib

from examples.emu3_video_repro.video_packet import (
    MODE_CLIP_3D_INDEP,
    MODE_FRAME_2D,
    VideoPacket,
    VideoTokenUnit,
    byte_breakdown,
    pack,
    unpack,
)


class VideoPacketTests(unittest.TestCase):
    def _sample_packet_2d(self) -> VideoPacket:
        return VideoPacket(
            task_id=42,
            mode=MODE_FRAME_2D,
            temporal_factor=1,
            sample_fps_x100=400,
            units=[
                VideoTokenUnit(0, 0, 0, 0, 0, [[0, 1, 2], [100, 200, 32767]]),
                VideoTokenUnit(1, 3, 3, 250, 250, [[5, 6, 7], [8, 9, 10]]),
            ],
            question="前方是否有红色目标？",
        )

    def _sample_packet_3d(self) -> VideoPacket:
        return VideoPacket(
            task_id=43,
            mode=MODE_CLIP_3D_INDEP,
            temporal_factor=4,
            sample_fps_x100=400,
            units=[
                VideoTokenUnit(0, 0, 9, 0, 750, [[1, 2], [3, 4]]),
                VideoTokenUnit(1, 12, 21, 1000, 1750, [[10, 20], [30, 40]]),
            ],
            question="",
        )

    def test_roundtrip_2d_and_3d(self):
        for pkt in (self._sample_packet_2d(), self._sample_packet_3d()):
            raw = pack(pkt)
            self.assertEqual(unpack(raw), pkt)
            bd = byte_breakdown(pkt)
            self.assertEqual(len(raw), bd["total_bytes"])

    def test_invalid_inputs_rejected(self):
        good_grid = [[0, 1], [2, 3]]
        bad_cases = [
            VideoPacket(1, MODE_FRAME_2D, 4, 400, [VideoTokenUnit(0, 0, 0, 0, 0, good_grid)]),  # tf 不匹配
            VideoPacket(1, MODE_CLIP_3D_INDEP, 1, 400, [VideoTokenUnit(0, 0, 3, 0, 250, good_grid)]),  # tf 不匹配
            VideoPacket(1, MODE_FRAME_2D, 1, 400, []),  # 空 units
            VideoPacket(1, MODE_FRAME_2D, 1, 400, [VideoTokenUnit(0, 5, 3, 0, 0, good_grid)]),  # 结束帧小于起始帧
            VideoPacket(1, MODE_FRAME_2D, 1, 400, [VideoTokenUnit(0, 0, 0, 0, 0, [[32768]])]),  # 超码本范围
            VideoPacket(1, MODE_FRAME_2D, 1, 400, [
                VideoTokenUnit(0, 3, 3, 250, 250, good_grid),
                VideoTokenUnit(1, 3, 3, 500, 500, good_grid),  # 帧号未严格递增
            ]),
        ]
        for pkt in bad_cases:
            with self.subTest(pkt=pkt), self.assertRaises(ValueError):
                pack(pkt)

    def test_corrupted_bytes_rejected(self):
        raw = pack(self._sample_packet_2d())
        for tampered in (
            raw[:-1],
            raw + b"\x00",
            b"EV99" + raw[4:],
            raw[:20] + bytes([raw[20] ^ 0xFF]) + raw[21:],
        ):
            with self.assertRaises(ValueError):
                unpack(tampered)

        # 合法 CRC 但内容被篡改（魔数错误）
        bad_body = b"EV02" + raw[4:-4]
        with self.assertRaises(ValueError):
            unpack(bad_body + struct.pack(">I", zlib.crc32(bad_body) & 0xFFFFFFFF))


if __name__ == "__main__":
    unittest.main()
