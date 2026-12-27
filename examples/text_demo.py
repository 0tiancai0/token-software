"""在仓库根目录运行 python -m examples.text_demo。"""

import argparse
import socket
import unicodedata

from src.common.protocol.text_tokens import HEADER, pack_text, tokenize, unpack_text


def udp_round_trip(packet: bytes) -> bytes:
    if len(packet) > 65507:
        raise ValueError("消息超过单个 IPv4 UDP 数据报的载荷上限")

    # 用本机的两个端口模拟机器人双方，接收端只读取收到的字节。
    with socket.socket(type=socket.SOCK_DGRAM) as receiver, socket.socket(type=socket.SOCK_DGRAM) as sender:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(2)
        sender.sendto(packet, receiver.getsockname())
        received = receiver.recv(65535)
    if received != packet:
        raise RuntimeError("收发的消息字节不一致")
    return received


def round_trip(text: str) -> None:
    packet = pack_text(text)
    received = udp_round_trip(packet)

    restored = unpack_text(received)
    if restored != text:
        raise RuntimeError("还原结果与发送内容不一致")
    original_size = len(text.encode("utf-8"))
    tokens = packet[HEADER.size:]
    print(f"输入：{text!r}")
    print(f"词元 ID（十六进制）：{tokens.hex(' ')}")
    print(f"原文 UTF-8 {original_size} 字节，词元载荷 {len(tokens)} 字节")
    print(f"UDP 发送 {len(packet)} 字节（含 {HEADER.size} 字节消息头），接收 {len(received)} 字节")
    print(f"还原：{restored!r}，与原文一致\n")


def qwen_round_trip(text: str, tokenizer) -> None:
    from src.common.protocol.qwen_tokens import pack_ids, unpack_ids

    ids = tokenizer.encode(text, add_special_tokens=False).ids
    packet = pack_ids(ids)
    received = udp_round_trip(packet)
    received_ids = unpack_ids(received)
    restored = tokenizer.decode(received_ids, skip_special_tokens=False)
    if received_ids != ids or restored != unicodedata.normalize("NFC", text):
        raise RuntimeError("收到的 ID 或解码后的文本有误")

    print(f"输入：{text!r}")
    print(f"Qwen 词元 ID（{len(ids)} 个）：{ids}")
    print(f"UTF-8 原文 {len(text.encode('utf-8'))} 字节，词元载荷 {len(packet) - HEADER.size} 字节")
    print(f"UDP 发送 {len(packet)} 字节（含 {HEADER.size} 字节消息头），接收 {len(received)} 字节")
    print(f"自定义词表对照（仅载荷）：{len(tokenize(text))} 字节")
    comparison = "与原文一致" if text == restored else "与 NFC 规范化后的文本一致"
    print(f"还原：{restored!r}，ID 一致，{comparison}\n")


def emu3_round_trip(text: str, tokenizer, codec) -> None:
    from src.common.protocol import emu3_tokens as emu3

    ids = codec.encode(text, tokenizer)
    if any(i >= emu3.VOCAB_SIZE for i in ids):
        raise ValueError("版本 3 只传普通文本。要按字面发送特殊标记，请使用 --emu3")
    packet = emu3.pack_ids(ids)
    received_ids = emu3.unpack_ids(udp_round_trip(packet))
    restored = codec.decode(received_ids, tokenizer)
    if received_ids != ids or restored != unicodedata.normalize("NFC", text):
        raise RuntimeError("Emu3 词元或还原文本不一致")
    print(f"输入：{text!r}")
    print(f"Emu3 词元 ID（{len(ids)} 个）：{ids}")
    print(f"UTF-8 原文 {len(text.encode('utf-8'))} 字节，UDP 消息 {len(packet)} 字节（含消息头）")
    print(f"接收端还原：{restored!r}，与原文{'完全一致' if restored == text else '经 NFC 规范化后一致'}\n")


def adaptive_round_trip(text: str, tokenizer) -> None:
    from src.common.protocol.qwen_tokens import VERSION, pack_adaptive, unpack_adaptive

    packet = pack_adaptive(text, tokenizer)
    received = udp_round_trip(packet)
    restored = unpack_adaptive(received, tokenizer)
    if restored != text:
        raise RuntimeError("还原结果与发送内容不一致")

    raw = text.encode("utf-8")
    mode = "Qwen ID" if packet[0] == VERSION else "自定义词表 + UTF-8"
    if packet[HEADER.size:] == raw:
        mode = "UTF-8（版本 1）"
    print(f"输入：{text!r}")
    print(f"自动选择：{mode}，原文 {len(raw)} 字节，载荷 {len(packet) - HEADER.size} 字节")
    print(f"UDP 发送 {len(packet)} 字节（含 {HEADER.size} 字节消息头），接收 {len(received)} 字节")
    print(f"还原：{restored!r}，与原文一致\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本机 UDP 文本词元收发实验")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--emu3", action="store_true", help="使用 Emu3-Chat 普通文本分词器")
    modes.add_argument("--emu3-official", action="store_true", help="使用官方 Emu3 AutoTokenizer")
    modes.add_argument("--qwen", action="store_true", help="使用 Qwen3-VL-2B-Instruct 文本分词器")
    modes.add_argument("--adaptive", action="store_true", help="自动选择较短的无损编码")
    parser.add_argument("text", nargs="*", help="要测试的指令，含空格时用引号括起")
    args = parser.parse_args()
    commands = args.text or ["机器人发现目标", "请确认前方是否有红色箱子？", "A区 12:30 🌧"]
    if args.emu3 or args.emu3_official:
        if args.emu3_official:
            from src.common.protocol import emu3_official as codec
        else:
            from src.common.protocol import emu3_tokens as codec

        tokenizer = codec.load_tokenizer()
        print(f"分词器：{type(tokenizer).__name__}（{codec.__name__}）")
        for command in commands:
            emu3_round_trip(command, tokenizer, codec)
    elif args.qwen or args.adaptive:
        from src.common.protocol.qwen_tokens import load_tokenizer

        tokenizer = load_tokenizer()
        run = adaptive_round_trip if args.adaptive else qwen_round_trip
        for command in commands:
            run(command, tokenizer)
    else:
        for command in commands:
            round_trip(command)
