r"""
Step 3: 弱网分层 Token 打包（Tier-0/1/2）+ 结构保护 + 动态自适应 + 原位补传原型
===================================================================================
本脚本将 idea&method.md 中的核心思路真正落地为一个可运行的最小通信原型（对接 TOK-11/14/16）：
1. 绕过官方“只输出压缩字符串”的黑盒，直接从 XLM-RoBERTa-large 提取每个词的底层保留概率 P(keep)；
2. 落地三大改良：
   - 结构原子化保护：把 (i)/(ii)/(iii) 序号与小标题（如 Token reduction:）整体保护，杜绝半残 `(iii`；
   - 安全否定词/数字硬保护：防止 `DO NOT move forward` 在弱网下发生语义反转；
   - 超短句直通（Bypass）+ 内容自适应动态阈值（vs 固定 rate 对比）；
3. 将消息切分为带原位索引 `orig_pos` 的三级包（Tier-0 骨架 / Tier-1 细节 / Tier-2 冗余），
   模拟弱网闭环：首包发 Tier-0 -> 接收端缺细节请求补传 Tier-1 -> 按 `orig_pos` 原地拼回（零重复传输），
   并对比明文 UTF-8、分层按需传输与 zlib 紧凑负载的真实字节数。

运行示例：
  .\.venv\Scripts\python.exe .\step3_weaknet_tiered_proto.py --case all
  .\.venv\Scripts\python.exe .\step3_weaknet_tiered_proto.py --case paper
  .\.venv\Scripts\python.exe .\step3_weaknet_tiered_proto.py --text "Your custom English text..."
"""
import env_config  # 锁定缓存到 `论文复现/hf_cache`

import argparse
import json
import re
import time
import zlib
from dataclasses import dataclass, asdict
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForTokenClassification, AutoTokenizer


# 安全/否定关键词白名单（防具身指令语义反转）
CRITICAL_KEYWORDS = {
    "not", "no", "never", "don't", "do", "stop", "warning", "danger",
    "prohibited", "forbid", "avoid", "cannot", "can't", "must", "detour",
}

# 并列序号正则（整体原子化，绝不切碎成半个 `(iii`）
LIST_MARKER_RE = re.compile(r"^(?:\([ivxlcdm]+\)|\(\d+\)|\d+\.|[a-z]\))$", re.IGNORECASE)

TEST_CASES = {
    "robot": (
        "WARNING: The ground ahead has collapsed! Robot Dog 1, DO NOT move forward. "
        "Immediately retreat 3 meters to the rear-left and ask Robot Dog 2 to bring a spare battery via the north passage."
    ),
    "paper": (
        "To extract knowledge from the LLM for effective prompt compression, our goal is to prompt GPT4 to generate "
        "compressed texts from original texts that meet the following criteria: "
        "(i) Token reduction: Compressed prompts should be short in length to reduce cost and speed up inference. "
        "(ii) Informativeness: Essential information should be retained. "
        "(iii) Faithfulness: Compressed prompts should remain faithful and avoid introducing hallucinated content "
        "to ensure accuracy when prompting LLMs in downstream tasks."
    ),
    "short": "STOP IMMEDIATELY!",
}


@dataclass
class TokenUnit:
    orig_pos: int
    text: str
    base_prob: float       # 模型原始 P(keep)
    final_score: float     # 叠加结构/安全保护后的最终权重
    role: str              # "struct" | "critical" | "normal"
    tier: int = 2          # 0=核心骨架, 1=细节补充, 2=冗余


def atomic_tokenize_english(text: str) -> list[str]:
    """
    先做“结构原子化”预切分：
    - 把 `(i)` / `(ii)` / `(iii)` / `1.` 等序号保留为不可分割的完整单元；
    - 把冒号 `:` 与前词分开但保留为独立结构符号，防止标题和正文粘连。
    """
    pattern = re.compile(
        r"\([ivxlcdm]+\)|\(\d+\)|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[:.!?,;]"
    )
    return pattern.findall(text)


def score_units_with_xlmr(tokenizer, model, device: str, text: str) -> tuple[list[TokenUnit], float]:
    """
    直接调用 XLM-RoBERTa-large 底层前向传播，把子词概率聚合回我们原子切分后的词单元，
    再叠加“结构边界保护”和“否定词/数字保护”权重。
    """
    words = atomic_tokenize_english(text)
    if not words:
        return [], 0.0

    # 用空格拼接原子词并启用 is_split_into_words=True，确保每个原子词能精准对齐到对应子词！
    encoded = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    word_ids = encoded.word_ids(batch_index=0)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        keep_probs = F.softmax(logits, dim=-1)[0, :, 1].cpu().tolist()
    if device == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000

    # 1) 将每个原子词下属的所有子词概率取最大值（避免多子词被拉低）
    word_subprobs: dict[int, list[float]] = {i: [] for i in range(len(words))}
    for sub_idx, w_idx in enumerate(word_ids):
        if w_idx is not None:
            word_subprobs[w_idx].append(keep_probs[sub_idx])

    # 2) 识别结构小标题（位于序号 `(i)` 之后、冒号 `:` 之前的词）
    heading_indices = set()
    for i, w in enumerate(words):
        if LIST_MARKER_RE.match(w):
            heading_indices.add(i)
            # 向后扫描最多 4 个词，如果遇到冒号 `:`，则把这段都标记为小标题骨架
            for j in range(i + 1, min(i + 6, len(words))):
                if words[j] == ":":
                    for k in range(i + 1, j + 1):
                        heading_indices.add(k)
                    break

    units: list[TokenUnit] = []
    for i, w in enumerate(words):
        probs = word_subprobs[i]
        base_p = max(probs) if probs else 0.5
        lower_w = w.lower()

        role = "normal"
        final_s = base_p

        if i in heading_indices:
            role = "struct"
            final_s = max(base_p, 0.96)  # 结构序号 + 小标题 + 冒号硬保护进骨架
        elif lower_w in CRITICAL_KEYWORDS or any(ch.isdigit() for ch in w):
            role = "critical"
            final_s = max(base_p, 0.95)  # 否定词、安全告警词、数字硬保护防反转

        units.append(
            TokenUnit(
                orig_pos=i,
                text=w,
                base_prob=round(base_p, 3),
                final_score=round(final_s, 3),
                role=role,
            )
        )
    return units, infer_ms


def assign_tiers(units: list[TokenUnit], short_bypass_len: int = 6) -> tuple[bool, float]:
    """
    为每个词分配 Tier-0 / Tier-1 / Tier-2，并同时计算“内容自适应动态保留率 (S_final >= 0.5)”。
    - 超短文本（词数 < short_bypass_len）：触发 Bypass，全部进 Tier-0 直通发送；
    - 常规文本：
      * Tier-0：所有 struct/critical 词，加上剩余词中得分最高的一部分（使 Tier-0 占约 35%–45%）
      * Tier-1：中间细节词（使 Tier-0 + Tier-1 覆盖约 70%）
      * Tier-2：低分语法虚词（后 30%）
    """
    n = len(units)
    if n == 0:
        return True, 1.0

    # 内容自适应动态阈值（类似 use_slingua threshold=0.5）：统计有多少比例的词绝对重要度 >= 0.5
    adaptive_keep_count = sum(1 for u in units if u.final_score >= 0.5)
    adaptive_rate = adaptive_keep_count / n

    if n < short_bypass_len:
        for u in units:
            u.tier = 0
        return True, 1.0

    # 按 final_score 降序排列确定分层阈值
    sorted_idx = sorted(range(n), key=lambda i: units[i].final_score, reverse=True)
    t0_target = max(1, int(round(n * 0.38)))
    t1_target = max(t0_target, int(round(n * 0.70)))

    tier0_set = {i for i in sorted_idx[:t0_target]}
    # 确保所有 struct / critical 词必进 Tier-0（宁可多几字节，绝不丢结构与否定词）
    for i, u in enumerate(units):
        if u.role in ("struct", "critical"):
            tier0_set.add(i)

    remaining = [i for i in sorted_idx if i not in tier0_set]
    need_t1 = max(0, t1_target - len(tier0_set))
    tier1_set = set(remaining[:need_t1])

    for i, u in enumerate(units):
        if i in tier0_set:
            u.tier = 0
        elif i in tier1_set:
            u.tier = 1
        else:
            u.tier = 2

    return False, adaptive_rate


def compact_symbol(token_text: str) -> str:
    """结构符号紧凑编码示例：把占 4~5 字节的 (i)/(ii)/(iii) 映射为极简 2 字节标记（如 `|1`）。"""
    roman_map = {"(i)": "|1", "(ii)": "|2", "(iii)": "|3", "(iv)": "|4", "(v)": "|5"}
    return roman_map.get(token_text.lower(), token_text)


def build_packet(units: list[TokenUnit], tier_id: int, use_compact_markers: bool = True) -> dict:
    """构造单层传输包（仅包含本层独有的 (orig_pos, token)，零重复）。"""
    items = []
    for u in units:
        if u.tier == tier_id:
            tok = compact_symbol(u.text) if use_compact_markers else u.text
            items.append([u.orig_pos, tok])
    return {"tier": tier_id, "items": items}


def reconstruct_text(received_packets: list[dict]) -> str:
    """接收端：按 orig_pos 原地无损拼回有序文本。"""
    merged = {}
    for pkt in received_packets:
        for pos, tok in pkt["items"]:
            merged[pos] = tok
    ordered = [merged[pos] for pos in sorted(merged.keys())]
    # 标点前去空格，使还原后的文本自然可读
    out = ""
    for tok in ordered:
        if tok in {":", ".", ",", "!", "?", ";"}:
            out += tok
        elif not out:
            out = tok
        else:
            out += " " + tok
    return out


def packet_wire_bytes(pkt: dict) -> tuple[int, int]:
    """返回 (紧凑 JSON UTF-8 字节数, zlib 压缩后字节数)。"""
    raw = json.dumps(pkt, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return len(raw), len(zlib.compress(raw, level=9))


def run_case(name: str, text: str, tokenizer, model, device: str) -> dict:
    units, infer_ms = score_units_with_xlmr(tokenizer, model, device, text)
    bypassed, adaptive_rate = assign_tiers(units)

    raw_bytes = len(text.encode("utf-8"))
    raw_zlib = len(zlib.compress(text.encode("utf-8"), level=9))

    pkt0 = build_packet(units, tier_id=0)
    pkt1 = build_packet(units, tier_id=1)
    pkt2 = build_packet(units, tier_id=2)

    p0_json, p0_zlib = packet_wire_bytes(pkt0)
    p1_json, p1_zlib = packet_wire_bytes(pkt1)
    p2_json, p2_zlib = packet_wire_bytes(pkt2)

    # 模拟弱网阶段 1：极弱网仅收到 Tier-0
    rx_stage1 = reconstruct_text([pkt0])
    # 模拟弱网阶段 2：接收端反馈缺细节，发送端仅补传 Tier-1（零重复），接收端原地拼回
    rx_stage2 = reconstruct_text([pkt0, pkt1])
    # 完整拼回（Tier-0 + Tier-1 + Tier-2）
    rx_full = reconstruct_text([pkt0, pkt1, pkt2])

    print("\n" + "=" * 86)
    print(f"测试场景 [{name}] | 推理耗时: {infer_ms:.1f} ms | 总词数: {len(units)} | 超短直通: {bypassed}")
    print(f"内容自适应动态保留率 (P_final >= 0.5): {adaptive_rate * 100:.1f}%（自动随信息密度变化，无需写死 rate）")
    print("=" * 86)
    print(f"【原文】 ({raw_bytes} B / zlib {raw_zlib} B):\n  {text}\n")

    print(f"【阶段 1：极弱网首包仅发 Tier-0】 (纯文本 {len(rx_stage1.encode('utf-8'))} B | JSON包 {p0_json} B | zlib包 {p0_zlib} B)")
    print(f"  接收端还原: {rx_stage1}")

    if not bypassed:
        cum_json = p0_json + p1_json
        cum_zlib = p0_zlib + p1_zlib
        print(f"\n【阶段 2：接收端反馈缺细节 -> 仅补传 Tier-1】 (补传 JSON {p1_json} B / zlib {p1_zlib} B | 累计纯文本 {len(rx_stage2.encode('utf-8'))} B / 累计zlib {cum_zlib} B)")
        print(f"  按 orig_pos 原地拼回: {rx_stage2}")
        print(f"\n【被留在发送端未发的 Tier-2 冗余词】 ({len(pkt2['items'])} 词, 省下 {p2_json} B):")
        print("  " + ", ".join(tok for _, tok in pkt2["items"]))
    else:
        print("\n【触发超短句直通保护 Bypass】：词数少于阈值，直接 100% 进 Tier-0 发送，避免误删清空！")

    return {
        "case": name,
        "infer_ms": round(infer_ms, 2),
        "word_count": len(units),
        "bypassed": bypassed,
        "adaptive_rate_pct": round(adaptive_rate * 100, 1),
        "raw_bytes": raw_bytes,
        "tier0_text_bytes": len(rx_stage1.encode("utf-8")),
        "tier0_zlib_bytes": p0_zlib,
        "tier0_plus_1_text_bytes": len(rx_stage2.encode("utf-8")),
        "tier0_plus_1_zlib_bytes": p0_zlib + p1_zlib,
        "stage1_reconstructed": rx_stage1,
        "stage2_reconstructed": rx_stage2,
        "full_reconstructed": rx_full,
        "packets": {"tier0": pkt0, "tier1": pkt1, "tier2": pkt2},
        "tokens": [asdict(u) for u in units],
    }


def main():
    parser = argparse.ArgumentParser(description="Step 3: 弱网分层打包与原位补传原型")
    parser.add_argument("--case", choices=["all", "robot", "paper", "short"], default="all")
    parser.add_argument("--text", type=str, default=None, help="自定义英文测试句")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device
    model_name = env_config.MODELS["xlmr"]
    print(f"正在加载 XLM-RoBERTa-large ({device})...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()

    # GPU 热身
    _ = score_units_with_xlmr(tokenizer, model, device, "Warmup sentence for CUDA kernel.")

    outputs = []
    if args.text:
        outputs.append(run_case("custom", args.text, tokenizer, model, device))
    else:
        keys = ["robot", "paper", "short"] if args.case == "all" else [args.case]
        for k in keys:
            outputs.append(run_case(k, TEST_CASES[k], tokenizer, model, device))

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "step3_tiered_proto_results.json"
    out_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整分层 Token 包样包已保存至: {out_path}")


if __name__ == "__main__":
    main()
