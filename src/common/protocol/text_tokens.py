"""双端共享的机器人指令词表与二进制编解码。"""

import struct


# UTF-8 编码不会出现 0xF5 到 0xFF，因此可用这些字节标记常用词。
# 更改映射时必须更新版本号，避免两端把同一编号解读成不同的词。
VERSION = 1
PHRASES = {
    0xF5: "机器人",
    0xF6: "发现",
    0xF7: "目标",
    0xF8: "前方",
    0xF9: "是否",
    0xFA: "障碍物",
    0xFB: "请确认",
    0xFC: "红色",
    0xFD: "箱子",
    0xFE: "返回",
    0xFF: "起点",
}
HEADER = struct.Struct("!BH")  # 1 字节词表版本，2 字节载荷长度（大端）


def tokenize(text: str) -> bytes:
    """将命中词表的短语替换为单字节 ID，其余内容保留 UTF-8 字节。"""
    tokens = text.encode("utf-8")
    for token_id, phrase in PHRASES.items():
        tokens = tokens.replace(phrase.encode("utf-8"), bytes([token_id]))
    return tokens


def pack_payload(version: int, payload: bytes) -> bytes:
    """不同词表共用相同的消息头，长度以字节为单位。"""
    if len(payload) > 65535:
        raise ValueError("词元载荷超过 65535 字节")
    return HEADER.pack(version, len(payload)) + payload


def unpack_payload(packet: bytes, expected_version: int) -> bytes:
    if len(packet) < HEADER.size:
        raise ValueError("消息头不完整")
    version, length = HEADER.unpack_from(packet)
    if version != expected_version:
        raise ValueError("词表版本不匹配")
    tokens = packet[HEADER.size:]
    if len(tokens) != length:
        raise ValueError("词元载荷长度不匹配")
    return tokens


def pack_text(text: str) -> bytes:
    """发送端调用，返回可交给通信模块的一条完整消息。"""
    return pack_payload(VERSION, tokenize(text))


def unpack_text(packet: bytes) -> str:
    """接收端调用，检查消息头并还原原文。"""
    tokens = unpack_payload(packet, VERSION)
    for token_id, phrase in PHRASES.items():
        tokens = tokens.replace(bytes([token_id]), phrase.encode("utf-8"))
    return tokens.decode("utf-8")
