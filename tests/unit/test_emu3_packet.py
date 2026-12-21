import struct
import unittest
import zlib

from src.common.protocol.emu3_packet import Packet, pack, unpack


class PacketTests(unittest.TestCase):
    def test_text(self):
        task = Packet(11, [104354, 99879, 100160], [])
        self.assertEqual(len(pack(task)), 28)
        self.assertEqual(unpack(pack(task)), task)

    def test_image_and_joint(self):
        for ids in ([], [0, 151642]):
            task = Packet(10, ids, [[0, 1, 2], [42, 256, 32767]])
            self.assertEqual(unpack(pack(task)), task)
            self.assertEqual(len(pack(task)), 19 + 12 + len(ids) * 3)

    def test_invalid_input(self):
        for task in (
            Packet(0, [], []), Packet(0, [], [[]]), Packet(-1, [1], []),
            Packet(1, [], [[1], [1, 2]]), Packet(1, [], [[0] * 65]),
            Packet(1, [], [[-1]]), Packet(1, [], [[32768]]), Packet(1, [151643], []),
        ):
            with self.subTest(task=task), self.assertRaises(ValueError):
                pack(task)

    def test_damaged_frame(self):
        data = pack(Packet(10, [0], [[1, 2]]))
        for invalid in (data[:-1], data + b"!", b"", data[:15] + b"x" + data[16:]):
            with self.assertRaises(ValueError):
                unpack(invalid)

    def test_invalid_payload_with_valid_checksum(self):
        body = pack(Packet(10, [0], [[1, 2]]))[:-4]
        for invalid in (b"ET02" + body[4:], body[:12] + b"\x80" + body[13:],
                        body[:8] + b"\x00\x40" + body[10:], body[:-1]):
            with self.assertRaises(ValueError):
                unpack(invalid + struct.pack(">I", zlib.crc32(invalid)))
