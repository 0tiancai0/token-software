"""离线核对两个词表和三种分词路径。运行 python -m examples.compare_tokenizers。"""

import argparse
import json
import unicodedata

from src.common.protocol import emu3_official, emu3_tokens, qwen_tokens


SAMPLES = [
    "机器人发现目标", "请确认前方是否有红色箱子？", "A区 12:30 🌧",
    "机器人A到B区，速度1.5m/s！🤖", "Robot A: don't stop!",
    "x=-1.25, y=+2.00; ID=00042", "路径 C:\\data\\a_1.jpg", "100% @#&*()",
    "  左转\t两次\r\n  ", "e\u0301", "你好，世界！", "", "🛰️📡",
    '{"task":"导航","target":[3,4]}', "通信" * 64,
]
MARKERS = ["<|extra_0|>", "<|object_ref_start|>", "<|im_end|>"]


def verify_vocab(official, light, qwen):
    # Qwen ByteLevel 用可打印字符表示字节，不能直接拿显示字符串和 bytes 比。
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in visible}
    rest = sorted(set(range(256)) - set(visible))
    table.update({chr(256 + i): b for i, b in enumerate(rest)})
    vocab = qwen.get_vocab(with_added_tokens=False)
    if len(vocab) != len(official.mergeable_ranks) or len(vocab) != light.n_vocab:
        raise AssertionError("普通词表大小不同")
    for token, i in vocab.items():
        raw = bytes(table[c] for c in token)
        if official.mergeable_ranks.get(raw) != i or light.decode_single_token_bytes(i) != raw:
            raise AssertionError(f"普通词元映射不同：Qwen ID {i}")
    config = json.loads(qwen.to_str())
    split = config["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    if split != emu3_tokens.PATTERN or config["normalizer"]["type"] != "NFC":
        raise AssertionError("Qwen 的预切分或规范化配置有变化")
    print(f"普通词表核验通过：{len(vocab):,} 个 ID 对应的字节全部一致。")


def compare(text, official, light, qwen, *, show=True):
    a = emu3_official.encode(text, official)
    b = emu3_tokens.encode(text, light)
    c = qwen.encode(text, add_special_tokens=False).ids
    restored = (
        emu3_official.decode(a, official),
        emu3_tokens.decode(b, light),
        qwen.decode(c, skip_special_tokens=False),
    )
    expected = unicodedata.normalize("NFC", text)
    if restored != (expected,) * 3:
        raise AssertionError(f"解码不一致：{text!r} -> {restored!r}")
    if show:
        print(f"\n输入 {text!r}\n官方 Emu3 {a}\n轻量 Emu3 {b}\nQwen3-VL  {c}")
        print(f"ID {'相同' if a == b == c else '不同'}，三方解码均为 {expected!r}")
    return a, b, c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="*", help="额外对比的文本")
    args = parser.parse_args()
    official = emu3_official.load_tokenizer()
    light = emu3_tokens.load_tokenizer()
    qwen = qwen_tokens.load_tokenizer()
    print(f"官方类 {type(official).__name__}，含特殊词元共 {len(official):,} 个")
    verify_vocab(official, light, qwen)
    for i, text in enumerate(SAMPLES):
        a, b, c = compare(text, official, light, qwen, show=i < 3)
        if not a == b == c:
            raise AssertionError(f"普通样例 ID 不一致：{text!r}")
        received = emu3_tokens.unpack_ids(emu3_tokens.pack_ids(a))
        if received != b or emu3_tokens.decode(received, light) != emu3_official.decode(b, official):
            raise AssertionError(f"跨实现解码不一致：{text!r}")
    print(f"\n{len(SAMPLES)} 条普通样例全部通过 ID、解码和 Emu3 跨实现打包验证。")
    for text in MARKERS + args.text:
        compare(text, official, light, qwen)
    if emu3_official.decode([151646], official) != MARKERS[0] or qwen.id_to_token(151646) != MARKERS[1]:
        raise AssertionError("特殊词元 151646 的映射有变化")


if __name__ == "__main__":
    main()
