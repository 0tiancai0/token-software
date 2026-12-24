r"""
Step 2 自由实验台 (step2_try_yourself.py)
=========================================
让你随时输入任意【英文】或【中文】指令，一键对比 mBERT 与 XLM-RoBERTa-large
在不同压缩率（默认 0.7 / 0.5 / 0.3）下的实际压缩效果与字节开销！

快速上手示例（在 PowerShell 中运行）：
  1) 用内置英文机器狗协同样例测试（默认对比双模型）：
     .\.venv\Scripts\python.exe .\step2_try_yourself.py --preset en1

  2) 用内置英文安全告警样例（测试 "DO NOT move forward" 否定词保留情况）：
     .\.venv\Scripts\python.exe .\step2_try_yourself.py --preset en2

  3) 自己随便写一句英文或中文，只跑 XLM-RoBERTa-large（更快）：
     .\.venv\Scripts\python.exe .\step2_try_yourself.py --models xlmr --text "Robot Dog 1 found a red first-aid kit near the second door on the east corridor. The floor ahead is flooded, please detour. Robot Dog 2, bring a spare battery through the north passage."

  4) 开启交互模式（加载一次模型后，可以连续输入多句话反复试，不用反复等加载！）：
     .\.venv\Scripts\python.exe .\step2_try_yourself.py --models xlmr --interactive
"""
import env_config  # 锁定缓存目录到 `论文复现/hf_cache`

import argparse
import gc
import time
import torch
from llmlingua import PromptCompressor


PRESETS = {
    "en1": (
        "Robot Dog 1 found a red first-aid kit near the second door on the east corridor. "
        "The door is half open and the floor ahead is flooded so you must detour. "
        "Please ask Robot Dog 2 to bring a spare battery and support from the north passage."
    ),
    "en2": (
        "WARNING: The ground ahead has collapsed! Robot Dog 1, DO NOT move forward under any circumstances. "
        "Immediately retreat 3 meters to the rear-left!"
    ),
    "en3": (
        "Robot Dog 1 status report: remaining battery is only 18 percent, left-rear leg joint temperature "
        "has risen to 62 degrees Celsius, currently parked on the west side of the second-floor staircase awaiting orders."
    ),
    "zh1": (
        "一号机器狗在走廊东侧第二个门附近发现一个红色急救箱，门半开着，"
        "前方地面有积水需要绕行，请二号机器狗携带备用电池从北侧通道过去支援。"
    ),
    "zh2": (
        "警告：前方地面坍塌，一号机器狗千万不要前进，立即向左后退三米！"
    ),
}


def compress_and_print(compressor: PromptCompressor, model_key: str, text: str, rates: list[float]):
    raw_bytes = len(text.encode("utf-8"))
    print(f"\n[{model_key}] 原文 ({raw_bytes} 字节): {text}")
    for rate in rates:
        t0 = time.perf_counter()
        res = compressor.compress_prompt(
            text,
            rate=rate,
            force_tokens=["\n", ".", "!", "?", "。", "！", "？"],
        )
        if compressor.device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        out = res["compressed_prompt"]
        out_bytes = len(out.encode("utf-8"))
        pct = (out_bytes / raw_bytes * 100) if raw_bytes else 0.0
        print(f"  rate={rate:<3} | {out_bytes:>3}B ({pct:>5.1f}%) | {ms:>5.1f} ms | {out}")


def main():
    parser = argparse.ArgumentParser(description="Step 2 中/英文自由压缩测试台")
    parser.add_argument("--models", nargs="+", choices=["mbert", "xlmr"], default=["xlmr", "mbert"])
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="en1", help="选择内置样例")
    parser.add_argument("--text", type=str, default=None, help="自定义输入文本（覆盖 --preset）")
    parser.add_argument("--rates", nargs="+", type=float, default=[0.7, 0.5, 0.3], help="要测试的压缩率列表")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--interactive", action="store_true", help="交互模式：模型只加载一次，连续输入句子测试")
    args = parser.parse_args()

    if args.interactive:
        model_key = args.models[0]
        print(f"正在加载 [{model_key}] 进入交互模式，请稍候...")
        compressor = PromptCompressor(
            model_name=env_config.MODELS[model_key],
            use_llmlingua2=True,
            device_map=args.device,
        )
        _ = compressor.compress_prompt("Warmup sentence.", rate=0.5)
        print("加载完成！输入任意英文或中文回车即可看压缩效果（输入 q 退出）：")
        while True:
            try:
                user_text = input("\n请输入文本 > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_text or user_text.lower() in {"q", "quit", "exit"}:
                break
            compress_and_print(compressor, model_key, user_text, args.rates)
        return

    text = args.text if args.text is not None else PRESETS[args.preset]
    for model_key in args.models:
        compressor = PromptCompressor(
            model_name=env_config.MODELS[model_key],
            use_llmlingua2=True,
            device_map=args.device,
        )
        _ = compressor.compress_prompt("Warmup sentence.", rate=0.5)
        compress_and_print(compressor, model_key, text, args.rates)
        del compressor
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
