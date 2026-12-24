r"""
Step 2: 双模型对比（mBERT vs XLM-RoBERTa-large）与 10 条双机器狗中文指令批量评测
==================================================================================
本脚本完成以下学习与评测任务：
1. 依次加载轻量版 mBERT (~110M) 与论文主力标准版 XLM-RoBERTa-large (~355M)，
   所有权重均通过 env_config 自动缓存到 `论文复现/hf_cache`；
2. 在 10 条具身协同中文测试样本（含导航、搜索、状态汇报、否定词告警、超短句、空文本边界）上，
   分别测试 4 档压缩率 rate = [1.0, 0.7, 0.5, 0.3]；
3. 量化统计并对比：
   - UTF-8 原始字节 vs 压缩后字节（以及去除 mBERT 拼接空格后的净字节）
   - 稳态单条推理延迟（ms）与峰值显存（MB）
   - 关键信息保留率（Critical Info Retention Rate）
   - 空文本 / 超短文本边界行为
4. 将完整实验结果保存为 `results/step2_benchmark_results.json`，供后续 TOK-6 验收直接引用。

运行示例：
  .\.venv\Scripts\python.exe step2_benchmark_eval.py
"""
import env_config  # 必须最先导入，锁定缓存到 `论文复现/hf_cache`

import argparse
import gc
import json
import time
from pathlib import Path
import torch
from llmlingua import PromptCompressor


RATES = [1.0, 0.7, 0.5, 0.3]


def evaluate_critical_facts(compressed_text: str, critical_facts: list[str]) -> tuple[int, int, list[str]]:
    """检查关键信息（目标、方位、数字、否定词）在去空格后的压缩文本中保留了多少。"""
    if not critical_facts:
        return 0, 0, []
    normalized = compressed_text.replace(" ", "")
    missing = [fact for fact in critical_facts if fact not in normalized]
    hit = len(critical_facts) - len(missing)
    return hit, len(critical_facts), missing


def safe_compress(compressor: PromptCompressor, text: str, rate: float) -> tuple[str, float, str | None]:
    """执行单条压缩，捕获空文本等边界异常并返回 (compressed_text, infer_ms, error_msg)。"""
    t0 = time.perf_counter()
    try:
        if rate >= 1.0:
            # rate=1.0 表示不压缩对照基线
            res_text = text
        else:
            res = compressor.compress_prompt(
                text,
                rate=rate,
                force_tokens=["\n", "。", "？", "！"],
            )
            res_text = res["compressed_prompt"]
        if compressor.device == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000
        return res_text, infer_ms, None
    except Exception as exc:
        infer_ms = (time.perf_counter() - t0) * 1000
        return "", infer_ms, f"{type(exc).__name__}: {exc}"


def run_model_benchmark(model_key: str, dataset: list[dict], device: str) -> dict:
    model_name = env_config.MODELS[model_key]
    print(f"\n{'=' * 78}")
    print(f"加载模型 [{model_key}]: {model_name} (device={device})")
    print(f"{'=' * 78}")

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    compressor = PromptCompressor(
        model_name=model_name,
        use_llmlingua2=True,
        device_map=device,
    )
    load_ms = (time.perf_counter() - t_load0) * 1000

    # 热身 2 次消除首次 CUDA Kernel 编译开销
    for _ in range(2):
        _ = compressor.compress_prompt("热身测试句子，用于预热显卡算子。", rate=0.5)
    if device == "cuda":
        torch.cuda.synchronize()

    per_rate_summary = {}
    detailed_records = []

    for rate in RATES:
        total_raw_bytes = 0
        total_comp_bytes = 0
        total_clean_bytes = 0
        total_hits = 0
        total_facts = 0
        latencies_ms = []
        edge_errors = []

        for sample in dataset:
            text = sample["text"]
            raw_bytes = len(text.encode("utf-8"))
            comp_text, infer_ms, err = safe_compress(compressor, text, rate)

            comp_bytes = len(comp_text.encode("utf-8"))
            clean_text = comp_text.replace(" ", "")
            clean_bytes = len(clean_text.encode("utf-8"))
            hit, total, missing = evaluate_critical_facts(comp_text, sample["critical_facts"])

            if err is not None:
                edge_errors.append({"id": sample["id"], "error": err})
            elif raw_bytes > 0:
                total_raw_bytes += raw_bytes
                total_comp_bytes += comp_bytes
                total_clean_bytes += clean_bytes
                total_hits += hit
                total_facts += total
                latencies_ms.append(infer_ms)

            detailed_records.append(
                {
                    "id": sample["id"],
                    "category": sample["category"],
                    "rate": rate,
                    "raw_text": text,
                    "raw_bytes": raw_bytes,
                    "compressed_text": comp_text,
                    "compressed_bytes": comp_bytes,
                    "clean_text": clean_text,
                    "clean_bytes": clean_bytes,
                    "infer_ms": round(infer_ms, 2),
                    "fact_hit": hit,
                    "fact_total": total,
                    "missing_facts": missing,
                    "error": err,
                }
            )

        avg_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
        raw_ratio = (total_comp_bytes / total_raw_bytes * 100) if total_raw_bytes else 0.0
        clean_ratio = (total_clean_bytes / total_raw_bytes * 100) if total_raw_bytes else 0.0
        fact_ret = (total_hits / total_facts * 100) if total_facts else 0.0

        per_rate_summary[str(rate)] = {
            "total_raw_bytes": total_raw_bytes,
            "total_compressed_bytes": total_comp_bytes,
            "total_clean_bytes": total_clean_bytes,
            "raw_byte_ratio_pct": round(raw_ratio, 1),
            "clean_byte_ratio_pct": round(clean_ratio, 1),
            "avg_infer_ms": round(avg_ms, 2),
            "fact_hit": total_hits,
            "fact_total": total_facts,
            "fact_retention_pct": round(fact_ret, 1),
            "edge_errors": edge_errors,
        }

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        if device == "cuda"
        else 0.0
    )

    # 释放显存以便加载下一个模型
    del compressor
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_key": model_key,
        "model_name": model_name,
        "device": device,
        "load_ms": round(load_ms, 1),
        "peak_vram_mb": peak_vram_mb,
        "summary_by_rate": per_rate_summary,
        "details": detailed_records,
    }


def print_comparison_report(results: dict[str, dict]):
    print("\n" + "#" * 86)
    print("Step 2 对比评测总表：mBERT (轻量版 110M) vs XLM-RoBERTa-large (标准版 355M)")
    print("#" * 86)
    header = (
        f"{'模型':<8} | {'显存(MB)':>8} | {'rate':>4} | {'官方字节占比':>12} | "
        f"{'去空格净占比':>12} | {'平均耗时(ms)':>12} | {'关键信息保留率':>14}"
    )
    print(header)
    print("-" * len(header) * 1)
    for key, data in results.items():
        for rate in RATES:
            s = data["summary_by_rate"][str(rate)]
            print(
                f"{key:<8} | {data['peak_vram_mb']:>8.1f} | {rate:>4.1f} | "
                f"{s['raw_byte_ratio_pct']:>11.1f}% | {s['clean_byte_ratio_pct']:>11.1f}% | "
                f"{s['avg_infer_ms']:>12.2f} | "
                f"{s['fact_hit']:>2d}/{s['fact_total']:<2d} ({s['fact_retention_pct']:>5.1f}%)"
            )

    print("\n--- 重点样例对比（S01 目标搜索 & S02 含否定词告警 @ rate=0.5）---")
    for sample_id in ("S01", "S02", "S09", "S10"):
        print(f"\n[{sample_id}]")
        for key, data in results.items():
            rec = next(r for r in data["details"] if r["id"] == sample_id and r["rate"] == 0.5)
            if rec["error"]:
                print(f"  {key:<6}: [异常] {rec['error']}")
            else:
                print(
                    f"  {key:<6} ({rec['compressed_bytes']}B -> 净{rec['clean_bytes']}B, 缺失={rec['missing_facts']}): "
                    f"{rec['compressed_text']}"
                )


def main():
    parser = argparse.ArgumentParser(description="Step 2: 双模型多档压缩率对比评测")
    parser.add_argument("--models", nargs="+", choices=["mbert", "xlmr"], default=["mbert", "xlmr"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    dataset = json.loads((here / "dataset_robot_dogs.json").read_text(encoding="utf-8"))

    all_results = {}
    for model_key in args.models:
        all_results[model_key] = run_model_benchmark(model_key, dataset, args.device)

    out_dir = here / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "step2_benchmark_results.json"
    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    print_comparison_report(all_results)
    print(f"\n完整实验数据已保存至: {out_path}")


if __name__ == "__main__":
    main()
