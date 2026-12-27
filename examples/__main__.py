"""在仓库根目录运行 python -m examples 查看实验入口。"""

import argparse
import json
from pathlib import Path
import runpy
import sys


COMMANDS = {
    "text": ("text_demo", "文本 UDP 回环，默认使用内置词表"),
    "setup": ("setup_emu3", "下载并校验 Emu3 资源，可选 --text-only"),
    "emu3": ("emu3_demo", "Emu3 文本、图片、联合编码与接收端重建"),
    "compare": ("compare_tokenizers", "官方 Emu3、轻量 Emu3 和 Qwen 词表对照"),
    "video": ("emu3_video_repro.step1_compare_ab", "视频 2D / 3D 编码对照"),
    "retransmit": ("emu3_video_repro.step2_tiered_retransmit", "按区域分级补传"),
    "weaknet": ("emu3_video_repro.step3_closed_loop_udp", "本机 UDP 弱网模拟"),
}


def main():
    parser = argparse.ArgumentParser(prog="python -m examples", description="Token 通信实验")
    commands = parser.add_subparsers(dest="command", title="选择实验")
    commands.add_parser("check", help="仅使用标准库，在内存中验证文本与图文回读")
    info = commands.add_parser("inspect", help="离线校验 ET01 / EV01 数据包并显示摘要")
    info.add_argument("file", type=Path)
    for name, (_, help_text) in COMMANDS.items():
        commands.add_parser(name, add_help=False, help=help_text)

    # 子模块自行解析参数，避免父解析器吞掉其 --help 或缩写选项。
    forwarded = sys.argv[1:2] if len(sys.argv) > 1 and sys.argv[1] in COMMANDS else None
    args = parser.parse_args(forwarded)
    if args.command in COMMANDS:
        # 将原参数完整交给实验模块，包括 --help 及含空格的输入。
        module = COMMANDS[args.command][0]
        original = sys.argv
        sys.argv = [original[0], *original[2:]]
        try:
            runpy.run_module("examples." + module, run_name="__main__", alter_sys=True)
        except ModuleNotFoundError as exc:
            if exc.name in ("src", "examples") or exc.name.startswith(("src.", "examples.")):
                raise
            parser.error(f"缺少 {exc.name}，请按 README 对应实验的依赖说明安装")
        except FileNotFoundError as exc:
            parser.error(str(exc))
        finally:
            sys.argv = original
        return

    if not args.command:
        parser.print_help()
        return

    from src.server.reassembly.inspect_packet import describe

    if args.command == "check":
        from src.common.protocol import emu3_packet, text_tokens

        phrase = "机器人发现目标"
        wire = text_tokens.pack_text(phrase)
        if text_tokens.unpack_text(wire) != phrase:
            raise RuntimeError("文本回读失败")
        print(f"文本 v1 · {len(wire)} B · {phrase}")
        sample = emu3_packet.Packet(1, [104354, 99879, 100160], [[0, 32767], [2, 3]])
        data = emu3_packet.pack(sample)
        if emu3_packet.unpack(data) != sample:
            raise RuntimeError("图文样包回读失败")
        print("ET01 · 固定文本 ID 与合成网格回读通过")
    else:
        try:
            data = args.file.read_bytes()
        except OSError as exc:
            parser.error(str(exc))
    try:
        print(json.dumps(describe(data), ensure_ascii=False, indent=2))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
