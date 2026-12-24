r"""
Step 1: LLMLingua-2 最小中文复现与底层 Token 打分机制解剖
=========================================================
本脚本做三件事：
1. 加载官方 LLMLingua-2 双分类编码器模型到 RTX 5060 GPU（或 CPU）；
2. 调用官方高层 API `compress_prompt(..., return_word_label=True)` 完成文本压缩，对比预热后的真实推理延迟与显存占用；
3. 直接调用模型底层前向传播 `softmax(logits)[:, :, 1]`，把每个中文字符/子词的【保留概率分数】打印出来，让你直观看到 LLMLingua-2 是怎么决定“谁留谁删”的。

运行示例：
  .\.venv\Scripts\python.exe step1_minimal_repro.py --model mbert --rate 0.5
"""
import env_config  # 必须最先导入，锁定模型缓存目录到 `论文复现/hf_cache`

import argparse
import time
import torch
import torch.nn.functional as F
from llmlingua import PromptCompressor


DEFAULT_TEXT = (
    "一号机器狗在走廊东侧第二个门附近发现一个红色急救箱，"
    "门半开着，前方地面有积水需要绕行，"
    "请二号机器狗携带备用电池从北侧通道过去支援。"
)


def inspect_token_probabilities(compressor: PromptCompressor, text: str):
    """直接复刻官方源码 prompt_compressor.py#L2385-L2405 的底层打分过程，查看每个 Token 的连续重要度概率。"""
    encoded = compressor.tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    input_ids = encoded["input_ids"].to(compressor.device)
    attention_mask = encoded["attention_mask"].to(compressor.device)

    with torch.no_grad():
        logits = compressor.model(input_ids=input_ids, attention_mask=attention_mask).logits
        # 二分类输出: index 0 = 丢弃概率, index 1 = 保留概率 (重要度分数)
        keep_probs = F.softmax(logits, dim=-1)[0, :, 1]

    tokens = compressor.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    pairs = []
    for tok, prob in zip(tokens, keep_probs.cpu().tolist()):
        if tok in compressor.special_tokens:
            continue
        clean_tok = tok.lstrip("▁")
        pairs.append((clean_tok, prob))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Step 1: LLMLingua-2 最小中文复现")
    parser.add_argument("--model", choices=["mbert", "xlmr"], default="mbert", help="选择轻量版 mbert 或标准版 xlmr")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rate", type=float, default=0.5, help="目标保留比例 (0~1)，例如 0.5 表示只保留约 50%")
    parser.add_argument("--text", type=str, default=DEFAULT_TEXT, help="待压缩的中文文本")
    args = parser.parse_args()

    model_name = env_config.MODELS[args.model]
    print(f"=== [1] 加载模型: {model_name} (device={args.device}) ===")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    compressor = PromptCompressor(
        model_name=model_name,
        use_llmlingua2=True,
        device_map=args.device,
    )
    load_ms = (time.perf_counter() - t0) * 1000

    # GPU 首次执行会有 CUDA Kernel 初始化开销，先做 1 次热身（Warm-up），测出真实的单条推理耗时
    _ = compressor.compress_prompt("热身测试。", rate=0.5)
    if args.device == "cuda":
        torch.cuda.synchronize()

    t1 = time.perf_counter()
    result = compressor.compress_prompt(
        args.text,
        rate=args.rate,
        force_tokens=["\n", "。", "？", "！"],
        return_word_label=True,
    )
    if args.device == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t1) * 1000

    vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if args.device == "cuda"
        else 0.0
    )

    raw_bytes = len(args.text.encode("utf-8"))
    comp_text = result["compressed_prompt"]
    comp_bytes = len(comp_text.encode("utf-8"))
    comp_no_space = comp_text.replace(" ", "")
    comp_no_space_bytes = len(comp_no_space.encode("utf-8"))

    print(f"模型加载耗时 : {load_ms:.1f} ms")
    print(f"单条推理耗时 : {infer_ms:.2f} ms (热身后稳态延迟)")
    if args.device == "cuda":
        print(f"峰值显存占用 : {vram_mb:.1f} MB (RTX 5060 共 8151 MB)")

    print("\n=== [2] 压缩前后文本与字节数对比 ===")
    print(f"原始文本 ({len(args.text)} 字 / {raw_bytes} UTF-8 字节):")
    print(f"  {args.text}")
    print(f"官方直接输出 ({len(comp_text)} 字符 / {comp_bytes} UTF-8 字节):")
    print(f"  {comp_text}")
    if comp_no_space != comp_text:
        print(f"去除拼接空格后 ({len(comp_no_space)} 字 / {comp_no_space_bytes} UTF-8 字节, 实际字节为原文 {comp_no_space_bytes / raw_bytes * 100:.1f}%):")
        print(f"  {comp_no_space}")

    print("\n=== [3] 底层解剖：每个 Token 的保留概率分数 P(keep) ===")
    token_probs = inspect_token_probabilities(compressor, args.text)
    # 解析官方 word_label 映射用于对照展示
    labeled_items = []
    if "fn_labeled_original_prompt" in result:
        for item in result["fn_labeled_original_prompt"].split("\t\t|\t\t"):
            if " " in item:
                w, lbl = item.rsplit(" ", 1)
                labeled_items.append((w, int(lbl)))

    for idx, (tok, prob) in enumerate(token_probs):
        bar = "█" * int(round(prob * 15))
        keep_mark = ""
        if idx < len(labeled_items):
            keep_mark = "✅保留" if labeled_items[idx][1] == 1 else "  丢弃"
        print(f"  [{idx:02d}] {tok:<4} | P(keep)={prob:.3f} | {bar:<15} | {keep_mark}")


if __name__ == "__main__":
    main()
