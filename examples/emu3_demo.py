"""单图、文本或图文联合编解码。接收端可只读取 packet.bin。"""

import argparse
import json
from pathlib import Path
import unicodedata

from src.client.tokenization.emu3_vision import VisionCodec
from src.common.protocol import emu3_tokens as text
from src.common.protocol.emu3_packet import Packet, pack, unpack


def run(args):
    vision = tokenizer = None
    if args.read:
        data = args.read.read_bytes()
        packet = unpack(data)
    else:
        ids, grid = [], []
        if args.text is not None:
            if not args.text.strip():
                raise ValueError("文本不能是空串或纯空白")
            tokenizer = text.load_tokenizer()
            ids = text.encode(args.text, tokenizer)
        if args.image:
            vision = VisionCodec(args.device)
            grid = vision.encode(args.image, args.size)
            print(f"输入图片 {args.image.stat().st_size} B，设备 {vision.model.device}")
        original = Packet(args.task_id, ids, grid)
        data = pack(original)
        if args.udp:
            from src.client.transport.loopback import udp_round_trip
            data = udp_round_trip(data)
            print("本机 UDP 回环收发成功")
        packet = unpack(data)
        if packet != original:
            raise RuntimeError("接收端词元与发送端不一致")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not args.read:
        (out / "packet.bin").write_bytes(data)
    report = {"format": "ET01", "task_id": packet.task_id, "packet_bytes": len(data)}
    if packet.text_ids:
        tokenizer = tokenizer or text.load_tokenizer()
        restored = text.decode(packet.text_ids, tokenizer)
        if args.text is not None and restored != unicodedata.normalize("NFC", args.text):
            raise RuntimeError("解码文本与 NFC 规范化结果不一致")
        report["text"] = {
            "codec": "Emu3-Chat ordinary NFC", "vocab_sha256": text.SHA256,
            "count": len(packet.text_ids), "bytes": len(packet.text_ids) * text.ID_BYTES,
            "ids": packet.text_ids, "decoded": restored,
        }
        print(f"文本 {len(packet.text_ids)} 个 Token，前 16 个 ID {packet.text_ids[:16]}")
        print(f"解码 {restored!r}")
    if packet.grid:
        vision = vision or VisionCodec(args.device)
        rows, cols = len(packet.grid), len(packet.grid[0])
        image = vision.decode(packet.grid)
        image.save(out / "reconstructed.png")
        report["image"] = {
            "codec": "Emu3-VisionTokenizer VQ", "rows": rows, "cols": cols,
            "count": rows * cols, "bytes": rows * cols * 2, "ids": packet.grid,
            "decoded_size": list(image.size),
        }
        print(f"图片 {rows} × {cols} = {rows * cols} 个 Token，首行前 16 个 ID {packet.grid[0][:16]}")
        print(f"有损重建 {image.width} × {image.height} 像素")
    (out / "tokens.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(f"应用层图文包 {len(data)} B，结果保存在 {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="普通文本或图片相关问题")
    parser.add_argument("--image", type=Path, help="本机图片路径")
    parser.add_argument("--read", type=Path, help="独立接收端读取二进制包")
    parser.add_argument("--task-id", type=int, default=1)
    parser.add_argument("--size", type=int, default=256, help="图片长边像素数，64 到 512 的 8 的倍数")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--udp", action="store_true", help="通过本机 UDP 发送并回读")
    parser.add_argument("--out", type=Path, default=Path("outputs/emu3"))
    args = parser.parse_args()
    if args.read and (args.image or args.text is not None or args.udp):
        parser.error("--read 不能与 --image、--text 或 --udp 同时使用")
    if not args.read and not args.image and args.text is None:
        parser.error("请提供 --image、--text 或 --read")
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
