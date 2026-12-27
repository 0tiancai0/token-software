"""接收端定向补传决策接口（FeedbackAdvisor）与两类内置策略（L1 锚点不确定性 / L2 Set-of-Mark VLM 适配器）。

设计目标：
- 让接收端在**没有原图**的情况下，仅凭已收到的部分 Token、重建画面与任务问题，自动决定是否终止以及补传哪些 (unit_idx, group_id)。
- 统一抽象 FeedbackAdvisor，使本地零大模型启发式（L1）、离线模拟 VLM、外部 OpenAI 兼容多模态 API 或未来 TOK-15 接收端推理模型可以无缝热插拔。
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .spatial_tiling import TileLayout


@dataclass(frozen=True)
class AdvisorContext:
    """传递给接收端决策器的只读观测上下文（绝不包含原始真值图像）。"""

    round_id: int
    question: str
    layout: TileLayout
    target_unit: int
    anchors_by_unit: dict[int, list[int]]
    received_groups_by_unit: dict[int, set[int]]
    missing_groups_by_unit: dict[int, list[int]]
    recon_image: Image.Image  # target_unit 的当前重建帧
    remaining_budget_bytes: int | None = None


@dataclass(frozen=True)
class AdvisorDecision:
    """接收端决策器输出：是否已足够作答，以及下一轮需要补传的 (unit_idx, group_id) 列表。"""

    confident: bool
    answer: str
    need_blocks: tuple[tuple[int, int], ...]
    reason: str
    scores: dict[int, float] = field(default_factory=dict)


class FeedbackAdvisor(Protocol):
    def decide(self, ctx: AdvisorContext) -> AdvisorDecision: ...


def _minmax(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-9:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


class UncertaintyAdvisor:
    """L1 零大模型自动决策器：纯靠接收端已有的强保护锚点在 4D 码本嵌入空间估计局部不确定性。

    原理：
    - 接收端虽然没有缺失块的细节，但已经掌握全图每个块的强保护锚点向量 e(u, g) ∈ R^4。
    - 若某缺失块 g 的锚点与上下左右邻居块锚点差异很大，说明此处处于物体边界/复杂结构区（非平坦墙面），
      单靠插值必然模糊，补传细节收益最高；若与上一时间单元同位置锚点变化大，说明出现了新运动目标。
    - 每轮挑选不确定性最高的 top_k 个缺失块发出 EF01；当所有缺失块得分低于阈值或无缺失块时自动终止。
    """

    def __init__(
        self,
        embedding_table: np.ndarray,
        top_k_per_round: int = 6,
        min_uncertainty: float = 0.15,
        spatial_weight: float = 0.70,
        scope: str = "target_unit",  # "target_unit" | "all_units"
    ) -> None:
        self.emb = np.asarray(embedding_table, dtype=np.float32)
        self.top_k_per_round = max(1, top_k_per_round)
        self.min_uncertainty = min_uncertainty
        self.spatial_weight = spatial_weight
        self.scope = scope

    def _score_unit_anchors(
        self, layout: TileLayout, unit_idx: int, anchors_by_unit: dict[int, list[int]]
    ) -> np.ndarray:
        cur_ids = np.asarray(anchors_by_unit[unit_idx], dtype=np.int64)
        cur_vecs = self.emb[cur_ids].reshape(layout.tile_rows, layout.tile_cols, -1)

        grad = np.zeros((layout.tile_rows, layout.tile_cols), dtype=np.float64)
        for tr in range(layout.tile_rows):
            for tc in range(layout.tile_cols):
                v = cur_vecs[tr, tc]
                diffs = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = tr + dr, tc + dc
                    if 0 <= nr < layout.tile_rows and 0 <= nc < layout.tile_cols:
                        diffs.append(float(np.linalg.norm(v - cur_vecs[nr, nc])))
                grad[tr, tc] = float(np.mean(diffs)) if diffs else 0.0
        grad_flat = grad.reshape(-1)

        if unit_idx > 0 and (unit_idx - 1) in anchors_by_unit:
            prev_ids = np.asarray(anchors_by_unit[unit_idx - 1], dtype=np.int64)
            prev_vecs = self.emb[prev_ids]
            delta = np.linalg.norm(cur_vecs.reshape(-1, cur_vecs.shape[-1]) - prev_vecs, axis=1)
            return self.spatial_weight * _minmax(grad_flat) + (1.0 - self.spatial_weight) * _minmax(delta)
        return _minmax(grad_flat)

    def decide(self, ctx: AdvisorContext) -> AdvisorDecision:
        units = [ctx.target_unit] if self.scope == "target_unit" else sorted(ctx.anchors_by_unit.keys())
        candidates: list[tuple[float, int, int]] = []
        target_scores: dict[int, float] = {}

        for u in units:
            scores = self._score_unit_anchors(ctx.layout, u, ctx.anchors_by_unit)
            if u == ctx.target_unit:
                target_scores = {g: round(float(scores[g]), 4) for g in range(ctx.layout.num_groups)}
            for g in ctx.missing_groups_by_unit.get(u, []):
                if float(scores[g]) >= self.min_uncertainty:
                    candidates.append((float(scores[g]), u, g))

        if not candidates:
            return AdvisorDecision(
                confident=True,
                answer="接收端高不确定性区域均已补齐（无大模型 L1 启发式终止）",
                need_blocks=(),
                reason="no_high_uncertainty_missing_blocks",
                scores=target_scores,
            )

        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        picked = tuple((u, g) for _, u, g in candidates[: self.top_k_per_round])
        top_score = candidates[0][0]
        return AdvisorDecision(
            confident=False,
            answer=f"检测到高不确定性缺失区域（最高分 {top_score:.3f}），请求补传 {len(picked)} 块",
            need_blocks=picked,
            reason=f"l1_anchor_gradient_top{len(picked)}",
            scores=target_scores,
        )


def render_set_of_mark_grid(
    image: Image.Image,
    layout: TileLayout,
    received_groups: set[int],
    requested_groups: set[int] | None = None,
    scale: int = 3,
) -> Image.Image:
    """在接收端重建画面上叠加 0..G-1 网格编号标尺（Set-of-Mark），供人眼或 VLM 直接点名缺失块。

    - 已收到细节的块：淡绿边框 + 左上角白色编号 `g`
    - 尚未收到细节的缺失块：半透明浅灰提示 + 醒目橙色标签 `?g`（表示可请求补传）
    - 本轮刚被点名补传的块：亮蓝色边框高亮
    """
    requested_groups = requested_groups or set()
    up = image.convert("RGBA").resize((image.width * scale, image.height * scale), Image.Resampling.BICUBIC)
    overlay = Image.new("RGBA", up.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    w, h = up.size
    cell_w = w / layout.cols
    cell_h = h / layout.rows

    for tile in layout.tiles:
        x0 = round(tile.c0 * cell_w)
        y0 = round(tile.r0 * cell_h)
        x1 = round(tile.c1 * cell_w) - 1
        y1 = round(tile.r1 * cell_h) - 1
        gid = tile.group_id

        if gid in requested_groups:
            outline = (45, 145, 255, 255)
            fill = (45, 145, 255, 55)
            tag_bg = (25, 110, 230, 230)
            label = f"+{gid}"
        elif gid in received_groups:
            outline = (55, 195, 105, 180)
            fill = (0, 0, 0, 0)
            tag_bg = (25, 120, 60, 185)
            label = f"{gid}"
        else:
            outline = (245, 155, 35, 215)
            fill = (120, 125, 138, 45)
            tag_bg = (210, 115, 15, 225)
            label = f"?{gid}"

        draw.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=2)
        tag_w = 10 + 6 * len(label)
        draw.rectangle([x0 + 2, y0 + 2, min(x1 - 1, x0 + tag_w), min(y1 - 1, y0 + 15)], fill=tag_bg)
        draw.text((x0 + 5, y0 + 4), label, fill=(255, 255, 255, 255), font=font)

    return Image.alpha_composite(up, overlay).convert("RGB")


def build_vlm_prompt(question: str, missing_groups: list[int], max_pick: int = 8) -> str:
    """构造标准 Set-of-Mark VLM 结构化提问词，要求输出 JSON（可直接对接 Qwen-VL / GPT-4o / Emu3-Chat）。"""
    return (
        "你是一个弱网视觉通信系统的接收端推理助手。图像已被划分为网格并标有编号：\n"
        "- 绿色数字表示该区域已收到高清细节；\n"
        "- 橙色带问号 `?编号` 表示该区域当前仅有低码率模糊轮廓，可向发送端请求补传。\n"
        f"当前任务问题：{question}\n"
        f"当前可请求补传的缺失块编号列表：{missing_groups}\n"
        f"请仅输出严格 JSON（不要加多余文字）：\n"
        '{"confident": true或false, "answer": "你的当前判断或答案", '
        f'"need_groups": [从缺失列表中挑选最多 {max_pick} 个最有助于回答该问题的块编号；若已足够作答则输出空列表 []]}}'
    )


def make_openai_compatible_vlm_callback(
    api_url: str,
    model: str,
    api_key: str | None = None,
    timeout_s: int = 45,
) -> Callable[[Image.Image, str, list[int]], dict]:
    """创建可插拔的 OpenAI 兼容多模态 VLM 回调（用于后续 TOK-15 真机联调，不落盘密钥）。"""
    key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def _call(som_image: Image.Image, prompt: str, missing_groups: list[int]) -> dict:
        buf = io.BytesIO()
        som_image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {key}"} if key else {}),
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        # 容错剥离 markdown 代码块包裹
        if text.startswith("```"):
            lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
            text = "\n".join(lines).strip()
        return json.loads(text)

    return _call


class MockSetOfMarkVLM:
    """离线确定性模拟 VLM 回调：分轮请求目标区域缺失块，用于无外网/无 8B 模型时验证 L2 多轮闭环与终止逻辑。"""

    def __init__(self, target_groups: list[int], max_pick_per_round: int = 8) -> None:
        self.target_groups = list(target_groups)
        self.max_pick_per_round = max(1, max_pick_per_round)

    def __call__(self, som_image: Image.Image, prompt: str, missing_groups: list[int]) -> dict:
        missing_set = set(missing_groups)
        still_missing = [g for g in self.target_groups if g in missing_set]
        if not still_missing:
            return {
                "confident": True,
                "answer": "目标关注区域所有关键细节已完整到达，置信度充足，终止补传。",
                "need_groups": [],
            }
        pick = still_missing[: self.max_pick_per_round]
        return {
            "confident": False,
            "answer": f"首轮轮廓可辨但目标区域尚缺 {len(still_missing)} 块细节，本轮点名补传 {len(pick)} 块。",
            "need_groups": pick,
        }


class SetOfMarkVLMAdvisor:
    """L2 多模态大模型（Set-of-Mark）接收端决策适配器。"""

    def __init__(
        self,
        vlm_callback: Callable[[Image.Image, str, list[int]], dict],
        max_pick_per_round: int = 8,
    ) -> None:
        self.vlm_callback = vlm_callback
        self.max_pick_per_round = max(1, max_pick_per_round)
        self.last_som_image: Image.Image | None = None
        self.last_prompt: str = ""

    def decide(self, ctx: AdvisorContext) -> AdvisorDecision:
        received = ctx.received_groups_by_unit.get(ctx.target_unit, set())
        missing = ctx.missing_groups_by_unit.get(ctx.target_unit, [])
        som_img = render_set_of_mark_grid(ctx.recon_image, ctx.layout, received)
        prompt = build_vlm_prompt(ctx.question, missing, max_pick=self.max_pick_per_round)
        self.last_som_image = som_img
        self.last_prompt = prompt

        if not missing:
            return AdvisorDecision(
                confident=True,
                answer="该时间单元所有空间块均已到达，无需继续补传。",
                need_blocks=(),
                reason="unit_fully_received",
            )

        raw = self.vlm_callback(som_img, prompt, missing)
        confident = bool(raw.get("confident", False))
        answer = str(raw.get("answer", ""))
        missing_set = set(missing)
        # 严格过滤 VLM 可能输出的非缺失/越界编号
        valid_gids: list[int] = []
        for g in raw.get("need_groups", []):
            if isinstance(g, int) and g in missing_set and g not in valid_gids:
                valid_gids.append(g)
            if len(valid_gids) >= self.max_pick_per_round:
                break

        if confident or not valid_gids:
            return AdvisorDecision(
                confident=True,
                answer=answer or "VLM 判断信息充分，终止补传。",
                need_blocks=(),
                reason="vlm_confident_stop" if confident else "vlm_empty_request_stop",
            )

        need_blocks = tuple((ctx.target_unit, g) for g in valid_gids)
        return AdvisorDecision(
            confident=False,
            answer=answer,
            need_blocks=need_blocks,
            reason=f"vlm_som_request_{len(need_blocks)}_blocks",
        )
