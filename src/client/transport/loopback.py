"""本机回环实验，发送和接收分别占用一个 UDP 端口。"""

import socket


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
