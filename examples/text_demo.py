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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本机 UDP 文本词元收发实验")
    parser.add_argument("--qwen", action="store_true", help="使用 Qwen3-VL-2B-Instruct 文本分词器")
    parser.add_argument("text", nargs="*", help="要测试的指令，含空格时用引号括起")
    args = parser.parse_args()
    commands = args.text or ["机器人发现目标", "请确认前方是否有红色箱子？", "A区 12:30 🌧"]
    if args.qwen:
        from src.common.protocol.qwen_tokens import load_tokenizer

        tokenizer = load_tokenizer()
        for command in commands:
            qwen_round_trip(command, tokenizer)
    else:
        for command in commands:
            round_trip(command)
