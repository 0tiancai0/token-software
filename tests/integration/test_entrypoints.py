"""跨模块回归。刻意禁用 site-packages，避免开发机上的模型掩盖依赖。"""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from examples.emu3_video_repro import video_packet as legacy
from src.common.protocol import emu3_packet, video_packet
from src.server.reassembly.inspect_packet import describe


def cli(*args):
    return subprocess.run(
        [sys.executable, "-B", "-S", "-X", "utf8", "-m", "examples", *args],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, encoding="utf-8",
    )


class EntryTests(unittest.TestCase):
    def test_navigation(self):
        root = Path(__file__).resolve().parents[2]
        for page in [root / "README.md", *(root / "docs").rglob("*.md")]:
            for target in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
                if "://" in target or target.startswith("#"):
                    continue
                path = page.parent / target.split("#")[0]
                self.assertTrue(path.exists(), f"{page.name} 中的链接失效：{target}")

    def test_fresh_checkout(self):
        result = cli("check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"packet_bytes": 36', result.stdout)

    def test_et01_file(self):
        data = emu3_packet.pack(emu3_packet.Packet(11, [104354, 99879, 100160], []))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "文本 样包.bin"
            path.write_bytes(data)
            result = cli("inspect", str(path))
            self.assertEqual(result.returncode, 0, result.stderr)
            info = json.loads(result.stdout)
            self.assertEqual((info["task_id"], info["packet_bytes"], info["text_id_bytes"]), (11, 28, 9))
            path.write_bytes(data[:-1])
            rejected = cli("inspect", str(path))
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("CRC32", rejected.stderr)

    def test_old_video_sender_and_new_receiver(self):
        unit = legacy.VideoTokenUnit(0, 10, 13, 500, 650, [[1, 2, 32767], [4, 5, 6]])
        packet = legacy.VideoPacket(13, legacy.MODE_CLIP_3D_INDEP, 4, 2000, [unit], "水杯？")
        data = legacy.pack(packet)
        self.assertEqual(video_packet.unpack(data), packet)
        info = describe(data)
        self.assertEqual(info["format"], "EV01")
        self.assertEqual(info["frames"], [10, 13])
        self.assertEqual(info["time_ms"], [500, 650])
        self.assertEqual(info["grid"], [2, 3])
        self.assertEqual(info["question_utf8_bytes"], 9)
        self.assertEqual(info["packet_bytes"], 63)
        with self.assertRaises(ValueError):
            describe(data[:-1])

    def test_unknown_format(self):
        with self.assertRaises(ValueError):
            describe(b"other")

    def test_help_preserves_old_options(self):
        for command, option in (("text", "--qwen"), ("emu3", "--read"), ("setup", "--text-only")):
            with self.subTest(command=command):
                result = cli(command, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(option, result.stdout)
