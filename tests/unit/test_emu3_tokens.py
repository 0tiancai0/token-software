import unittest

from src.common.protocol import emu3_tokens as codec
from src.common.protocol.text_tokens import pack_payload


class Emu3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = codec.load_tokenizer()

    def test_known_ids(self):
        self.assertEqual(codec.encode("机器人发现目标", self.tokenizer),
                         [104354, 99879, 100160])

    def test_round_trip(self):
        for text in ("", "A区 12:30 🌧", "x=-1.5m/s\r\n  #42", "<|im_end|>"):
            with self.subTest(text=text):
                ids = codec.encode(text, self.tokenizer)
                received = codec.unpack_ids(codec.pack_ids(ids))
                self.assertEqual(ids, received)
                self.assertEqual(codec.decode(received, self.tokenizer), text)

    def test_nfc(self):
        ids = codec.encode("e\u0301", self.tokenizer)
        self.assertEqual(codec.decode(ids, self.tokenizer), "é")

    def test_invalid_packet(self):
        for packet in (b"", pack_payload(2, b""), pack_payload(3, b"x"),
                       codec.pack_ids([1])[:-1], pack_payload(3, b"\xff" * 3)):
            with self.assertRaises(ValueError):
                codec.unpack_ids(packet)

    def test_limits(self):
        for ids in ([-1], [codec.VOCAB_SIZE], [0] * 21846):
            with self.assertRaises(ValueError):
                codec.pack_ids(ids)
        ids = [codec.VOCAB_SIZE - 1] * 21845
        self.assertEqual(codec.unpack_ids(codec.pack_ids(ids)), ids)

    def test_incomplete_utf8(self):
        with self.assertRaises(UnicodeDecodeError):
            codec.decode([self.tokenizer.encode_single_token(b"\xf0")], self.tokenizer)
