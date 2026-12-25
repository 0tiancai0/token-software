r"""阶段三原型：本机双端口 UDP + 固定种子弱网丢包模拟 + 多轮自动定向补传闭环（L1 无大模型 / L2 Set-of-Mark VLM）。

运行示例（在 token-software 仓库根目录执行）：
    # 1) L1 无大模型自动选块 + 15% 弱网丢包 + 50 kbps 带宽限速（真实实验室视频 10 fps 方式 B1）
    .\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step3_closed_loop_udp ^
        --video <video.mp4> --mode clip_3d --sample-fps 10 --max-frames 16 ^
        --advisor uncertainty --target-unit 2 --loss-rate 0.15 --bandwidth-kbps 50 --delay-ms 80

    # 2) L2 Set-of-Mark VLM 多轮点名补传闭环 + 编号标尺图（真实实验室视频 1.5 fps 方式 A）
    .\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step3_closed_loop_udp ^
        --video <video.mp4> --mode frame_2d --sample-fps 1.5 --max-frames 16 ^
        --advisor mock_vlm --target-unit 10 --roi-box 0.42,0.22,0.66,0.72 --loss-rate 0.15 --bandwidth-kbps 50
"""

from __future__ import annotations

import argparse
import json
import random
import socket
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .feedback_policy import (
    AdvisorContext,
    FeedbackAdvisor,
    MockSetOfMarkVLM,
    SetOfMarkVLMAdvisor,
    UncertaintyAdvisor,
    make_openai_compatible_vlm_callback,
    render_set_of_mark_grid,
)
from .generate_sample_video import _encode_frames_to_mp4, generate_patrol_clips
from .latent_restore import decode_unit_r3
from .spatial_tiling import TileLayout, build_tile_layout, score_and_tier_units
from .step1_compare_ab import sample_video_frames
from .step2_tiered_retransmit import _metrics_full_and_roi, _parse_roi_box
from .tiered_packet import (
    ReceiverSession,
    SenderSession,
    unpack_ef01,
    unpack_ev02,
)
from .video_codec import Emu3VideoCodec
from .video_packet import MODE_CLIP_3D_INDEP, MODE_FRAME_2D


@dataclass
class DatagramLog:
    seq: int
    direction: str  # "TX->RX" | "RX->TX"
    kind: str       # "ANCHOR_STRONG" | "DETAIL_CHUNK" | "EF01_FEEDBACK"
    round_id: int
    bytes: int
    dropped: bool
    sim_transfer_ms: float


class WeakUDPLink:
    """本机真实双端口 UDP 套接字 + 固定种子弱网模拟器（可控丢包、带宽与单向时延）。"""

    def __init__(
        self,
        seed: int = 42,
        loss_rate: float = 0.15,
        bandwidth_kbps: float = 50.0,
        one_way_delay_ms: float = 80.0,
    ) -> None:
        if not (0.0 <= loss_rate < 1.0):
            raise ValueError("loss_rate 必须在 [0.0, 1.0) 之间")
        if bandwidth_kbps <= 0:
            raise ValueError("bandwidth_kbps 必须大于 0")
        self.seed = seed
        self.loss_rate = loss_rate
        self.bandwidth_kbps = bandwidth_kbps
        self.one_way_delay_ms = one_way_delay_ms
        self.rng = random.Random(seed)
        self.logs: list[DatagramLog] = []
        self._seq = 0

        self.tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.tx_sock.bind(("127.0.0.1", 0))
        self.rx_sock.bind(("127.0.0.1", 0))
        self.tx_sock.settimeout(2.0)
        self.rx_sock.settimeout(2.0)
        self.tx_addr = self.tx_sock.getsockname()
        self.rx_addr = self.rx_sock.getsockname()

    def close(self) -> None:
        self.tx_sock.close()
        self.rx_sock.close()

    def _sim_ms(self, nbytes: int) -> float:
        # 序列化发送时间 (ms) + 单向传播时延 (ms)
        return (nbytes * 8.0) / self.bandwidth_kbps + self.one_way_delay_ms

    def send_tx_to_rx(self, payload: bytes, kind: str, round_id: int, strong_protect: bool = False) -> bytes | None:
        """发送端经真实本机 UDP 发向接收端；strong_protect=True 模拟锚点强纠错/ARQ 保障送达。"""
        self._seq += 1
        sim_ms = self._sim_ms(len(payload))
        dropped = False if strong_protect else (self.rng.random() < self.loss_rate)
        self.logs.append(DatagramLog(self._seq, "TX->RX", kind, round_id, len(payload), dropped, round(sim_ms, 2)))
        if dropped:
            return None
        self.tx_sock.sendto(payload, self.rx_addr)
        received, _ = self.rx_sock.recvfrom(65535)
        return received

    def send_rx_to_tx(self, payload: bytes, round_id: int, strong_protect: bool = True) -> bytes | None:
        """接收端经真实本机 UDP 回传 EF01 反馈包（默认强保护送达，也可设 strong_protect=False 测反向丢包）。"""
        self._seq += 1
        sim_ms = self._sim_ms(len(payload))
        dropped = False if strong_protect else (self.rng.random() < self.loss_rate)
        self.logs.append(
            DatagramLog(self._seq, "RX->TX", "EF01_FEEDBACK", round_id, len(payload), dropped, round(sim_ms, 2))
        )
        if dropped:
            return None
        self.rx_sock.sendto(payload, self.tx_addr)
        received, _ = self.tx_sock.recvfrom(65535)
        return received

    def summary(self) -> dict:
        tx_logs = [x for x in self.logs if x.direction == "TX->RX"]
        rx_logs = [x for x in self.logs if x.direction == "RX->TX"]
        return {
            "seed": self.seed,
            "loss_rate": self.loss_rate,
            "bandwidth_kbps": self.bandwidth_kbps,
            "one_way_delay_ms": self.one_way_delay_ms,
            "tx_datagrams_sent": len(tx_logs),
            "tx_datagrams_dropped": sum(1 for x in tx_logs if x.dropped),
            "tx_wire_bytes_total": sum(x.bytes for x in tx_logs),
            "tx_delivered_bytes": sum(x.bytes for x in tx_logs if not x.dropped),
            "rx_feedback_datagrams": len(rx_logs),
            "rx_feedback_wire_bytes": sum(x.bytes for x in rx_logs),
            "simulated_total_network_ms": round(sum(x.sim_transfer_ms for x in self.logs), 2),
        }


def run_udp_closed_loop(
    tx: SenderSession,
    rx: ReceiverSession,
    link: WeakUDPLink,
    advisor: FeedbackAdvisor,
    decode_unit_fn,
    target_unit: int,
    max_rounds: int = 3,
    max_forward_bytes: int | None = None,
    blocks_per_chunk: int = 4,
) -> dict:
    """运行多轮弱网 UDP 定向补传闭环，返回逐轮日志、终止原因与每轮重建帧。"""
    assert tx.layout is not None
    round_records: list[dict] = []
    round_images: list[tuple[str, Image.Image]] = []
    som_snapshots: list[tuple[int, Image.Image]] = []

    # --- Round 0: 强保护锚点骨架 + 弱保护 Tier-0 细节分片经 UDP 发送 ---
    anchor_pkt = tx.build_anchor_only_packet()
    delivered_anchor = link.send_tx_to_rx(anchor_pkt, kind="ANCHOR_STRONG", round_id=0, strong_protect=True)
    assert delivered_anchor is not None
    rx.apply_packet(delivered_anchor)

    tier0_pairs = [(u_idx, g) for u_idx, plan in enumerate(tx.tier_plans) for g in plan.tier0_groups]
    r0_chunks = tx.build_detail_chunk_packets(
        tier0_pairs, round_id=0, blocks_per_chunk=blocks_per_chunk, count_as_initial=True
    )
    r0_dropped_blocks: list[tuple[int, int]] = []
    r0_delivered_blocks: list[tuple[int, int]] = []
    for raw_chunk, sub_pairs in r0_chunks:
        delivered = link.send_tx_to_rx(raw_chunk, kind="DETAIL_CHUNK", round_id=0, strong_protect=False)
        if delivered is None:
            r0_dropped_blocks.extend(sub_pairs)
        else:
            rx.apply_packet(delivered)
            tx.mark_acked(sub_pairs)
            r0_delivered_blocks.extend(sub_pairs)

    cur_frames = decode_unit_fn(rx, target_unit)
    showcase_local_idx = 1 if len(cur_frames) == 4 else 0
    round_images.append((f"Round 0 (Loss {len(r0_dropped_blocks)} blk)", cur_frames[showcase_local_idx]))
    round_records.append(
        {
            "round_id": 0,
            "event": "initial_tier0_udp",
            "delivered_blocks_count": len(r0_delivered_blocks),
            "dropped_blocks_count": len(r0_dropped_blocks),
            "dropped_blocks": r0_dropped_blocks,
            "coverage": rx.coverage_stats(),
            "tx_wire_bytes_cum": link.summary()["tx_wire_bytes_total"],
            "rx_feedback_bytes_cum": link.summary()["rx_feedback_wire_bytes"],
        }
    )

    termination_reason = "max_rounds_reached"
    final_answer = ""

    # --- Round 1..max_rounds: 接收端决策 -> UDP EF01 -> 发送端零重复定向补传 -> UDP EV02 DELTA ---
    for r_id in range(1, max_rounds + 1):
        received_map = {u: set(rx.received_details.get(u, {}).keys()) for u in rx.anchors}
        missing_map = {
            u: [g for g in range(tx.layout.num_groups) if g not in received_map[u]] for u in rx.anchors
        }
        cur_wire_fwd = link.summary()["tx_wire_bytes_total"]
        rem_budget = None if max_forward_bytes is None else max(0, max_forward_bytes - cur_wire_fwd)

        ctx = AdvisorContext(
            round_id=r_id,
            question=rx.question,
            layout=tx.layout,
            target_unit=target_unit,
            anchors_by_unit=rx.anchors,
            received_groups_by_unit=received_map,
            missing_groups_by_unit=missing_map,
            recon_image=cur_frames[showcase_local_idx],
            remaining_budget_bytes=rem_budget,
        )
        decision = advisor.decide(ctx)
        final_answer = decision.answer

        # 保存本轮 Set-of-Mark 网格编号图（用于直观展示“接收端看到了什么、点了哪些格”）
        req_on_target = {g for (u, g) in decision.need_blocks if u == target_unit}
        som_snapshots.append(
            (r_id, render_set_of_mark_grid(ctx.recon_image, tx.layout, received_map[target_unit], req_on_target))
        )

        if decision.confident or not decision.need_blocks:
            termination_reason = decision.reason
            round_records.append(
                {
                    "round_id": r_id,
                    "event": "terminated_by_advisor",
                    "reason": termination_reason,
                    "answer": decision.answer,
                    "coverage": rx.coverage_stats(),
                }
            )
            break

        if rem_budget is not None and rem_budget < 60:
            termination_reason = "budget_exhausted"
            round_records.append(
                {
                    "round_id": r_id,
                    "event": "terminated_by_budget",
                    "reason": termination_reason,
                    "remaining_budget_bytes": rem_budget,
                    "coverage": rx.coverage_stats(),
                }
            )
            break

        ef01 = rx.build_feedback_for_targets(list(decision.need_blocks), round_id=r_id)
        if ef01 is None:
            termination_reason = "all_requested_already_received"
            break

        delivered_ef = link.send_rx_to_tx(ef01, round_id=r_id, strong_protect=True)
        assert delivered_ef is not None

        # 发送端校验合法性并按剩余预算挑出允许补发的块（丢包未 ack 块允许恢复，已 ack 块严格零重复）
        res = tx.handle_feedback(delivered_ef, max_delta_bytes=rem_budget, allow_resend_unacked=True)
        if not res.sent_blocks:
            termination_reason = "budget_exhausted" if res.deferred_by_budget else "no_valid_missing_blocks"
            round_records.append(
                {
                    "round_id": r_id,
                    "event": "terminated_by_sender",
                    "reason": termination_reason,
                    "skipped_duplicate": res.skipped_duplicate,
                    "rejected_invalid": res.rejected_invalid,
                    "deferred_by_budget": res.deferred_by_budget,
                    "coverage": rx.coverage_stats(),
                }
            )
            break

        # 将本轮获批补传的块拆成小数据报经有损 UDP 发回接收端
        # （先撤销 handle_feedback 预加的整包字节计数，改按真实分片 UDP 计数）
        tx.forward_bytes_retransmit -= len(res.packet_bytes) if res.packet_bytes else 0
        delta_chunks = tx.build_detail_chunk_packets(
            res.sent_blocks, round_id=r_id, blocks_per_chunk=blocks_per_chunk, count_as_initial=False
        )
        r_delivered: list[tuple[int, int]] = []
        r_dropped: list[tuple[int, int]] = []
        for raw_chunk, sub_pairs in delta_chunks:
            delivered_delta = link.send_tx_to_rx(raw_chunk, kind="DETAIL_CHUNK", round_id=r_id, strong_protect=False)
            if delivered_delta is None:
                r_dropped.extend(sub_pairs)
            else:
                rx.apply_packet(delivered_delta)
                tx.mark_acked(sub_pairs)
                r_delivered.extend(sub_pairs)

        cur_frames = decode_unit_fn(rx, target_unit)
        round_images.append((f"After R{r_id} (+{len(r_delivered)} blk)", cur_frames[showcase_local_idx]))
        round_records.append(
            {
                "round_id": r_id,
                "event": "retransmit_round",
                "advisor_reason": decision.reason,
                "advisor_answer": decision.answer,
                "requested_blocks": list(decision.need_blocks),
                "feedback_bytes": len(ef01),
                "approved_blocks": res.sent_blocks,
                "recovered_lost_blocks": res.recovered_lost_blocks,
                "delivered_blocks": r_delivered,
                "dropped_in_transit": r_dropped,
                "skipped_duplicate": res.skipped_duplicate,
                "rejected_invalid": res.rejected_invalid,
                "deferred_by_budget": res.deferred_by_budget,
                "coverage": rx.coverage_stats(),
                "tx_wire_bytes_cum": link.summary()["tx_wire_bytes_total"],
                "rx_feedback_bytes_cum": link.summary()["rx_feedback_wire_bytes"],
            }
        )

    return {
        "termination_reason": termination_reason,
        "final_answer": final_answer,
        "rounds": round_records,
        "round_images": round_images,
        "som_snapshots": som_snapshots,
        "final_target_frames": cur_frames,
    }


def _save_evolution_sheet(
    orig: Image.Image,
    round_images: list[tuple[str, Image.Image]],
    full_rec: Image.Image,
    out_path: Path,
) -> None:
    panels = [("Original", orig)] + round_images + [("Full 100%", full_rec)]
    w, h = orig.size
    pad = 10
    top_h = 26
    sheet = Image.new("RGB", (len(panels) * (w + pad) + pad, top_h + h + pad), (246, 248, 252))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, img) in enumerate(panels):
        x = pad + i * (w + pad)
        draw.text((x + 2, 7), label, fill=(22, 28, 38), font=font)
        sheet.paste(img, (x, top_h))
    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--mode", choices=["frame_2d", "clip_3d"], default="clip_3d")
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--target-blocks", type=int, default=48)
    parser.add_argument("--tier0-ratio", type=float, default=0.30)
    parser.add_argument("--advisor", choices=["uncertainty", "mock_vlm", "openai_vlm"], default="uncertainty")
    parser.add_argument("--target-unit", type=int, default=2)
    parser.add_argument("--roi-box", type=str, default="0.30,0.12,0.78,0.82")
    parser.add_argument("--question", type=str, default="画面中关键目标的状态是什么？")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=8, help="每轮最多请求补传的块数")
    parser.add_argument("--max-forward-bytes", type=int, default=None, help="可选前向总字节硬预算上限")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-rate", type=float, default=0.15)
    parser.add_argument("--bandwidth-kbps", type=float, default=50.0)
    parser.add_argument("--delay-ms", type=float, default=80.0)
    parser.add_argument("--vlm-api-url", type=str, default="")
    parser.add_argument("--vlm-model", type=str, default="")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "outputs" / "step3_udp")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    if args.video is None:
        src_mp4, _ = generate_patrol_clips(base_dir / "sample_videos")
        video_path = src_mp4
    else:
        video_path = args.video

    mode = MODE_FRAME_2D if args.mode == "frame_2d" else MODE_CLIP_3D_INDEP
    sampled, video_meta = sample_video_frames(video_path, args.sample_fps, args.max_frames)
    raw_images = [sf.image for sf in sampled]

    codec = Emu3VideoCodec(device=args.device)
    emb = codec.model.quantize.embedding.weight.detach().float().cpu().numpy()
    if codec.model.device.type == "cuda":
        _ = codec.run_frame_2d([raw_images[0]], long_edge=args.size)

    if mode == MODE_FRAME_2D:
        aligned, grids, full_recon, _ = codec.run_frame_2d(raw_images, long_edge=args.size)
        unit_metas = [(sf.frame_idx, sf.frame_idx, sf.timestamp_ms, sf.timestamp_ms) for sf in sampled]
    else:
        aligned, grids, full_recon, _ = codec.run_clip_3d_indep(raw_images, long_edge=args.size)
        unit_metas = [
            (
                sampled[c * 4].frame_idx,
                sampled[c * 4 + 3].frame_idx,
                sampled[c * 4].timestamp_ms,
                sampled[c * 4 + 3].timestamp_ms,
            )
            for c in range(len(grids))
        ]

    rows, cols = len(grids[0]), len(grids[0][0])
    layout = build_tile_layout(rows, cols, target_blocks=args.target_blocks)
    plans = score_and_tier_units(grids, emb, layout, tier0_ratio=args.tier0_ratio, tier1_cum_ratio=0.60)
    target_unit = min(max(0, args.target_unit), len(grids) - 1)
    roi_box = _parse_roi_box(args.roi_box)
    roi_groups = layout.blocks_overlapping_box(*roi_box)

    if args.advisor == "uncertainty":
        advisor: FeedbackAdvisor = UncertaintyAdvisor(emb, top_k_per_round=args.top_k, scope="target_unit")
    elif args.advisor == "mock_vlm":
        advisor = SetOfMarkVLMAdvisor(MockSetOfMarkVLM(roi_groups, max_pick_per_round=args.top_k), max_pick_per_round=args.top_k)
    else:
        if not args.vlm_api_url or not args.vlm_model:
            raise ValueError("openai_vlm 模式必须提供 --vlm-api-url 与 --vlm-model")
        cb = make_openai_compatible_vlm_callback(args.vlm_api_url, args.vlm_model)
        advisor = SetOfMarkVLMAdvisor(cb, max_pick_per_round=args.top_k)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    h264_path = out_dir / "baseline_h264_same_frames.mp4"
    _encode_frames_to_mp4(aligned, h264_path, fps=max(1, round(video_meta["effective_sample_fps"])), crf=23)
    h264_bytes = h264_path.stat().st_size

    tx = SenderSession(301, mode, layout, unit_metas, grids, plans, question=args.question)
    rx = ReceiverSession()
    link = WeakUDPLink(
        seed=args.seed,
        loss_rate=args.loss_rate,
        bandwidth_kbps=args.bandwidth_kbps,
        one_way_delay_ms=args.delay_ms,
    )

    def _decode_target(rx_sess: ReceiverSession, u_idx: int) -> list[Image.Image]:
        assert rx_sess.layout is not None and rx_sess.mode is not None
        return decode_unit_r3(
            codec, rx_sess.layout, rx_sess.anchors[u_idx], rx_sess.received_details.get(u_idx, {}), emb, rx_sess.mode
        )

    t0 = time.perf_counter()
    try:
        loop_res = run_udp_closed_loop(
            tx=tx,
            rx=rx,
            link=link,
            advisor=advisor,
            decode_unit_fn=_decode_target,
            target_unit=target_unit,
            max_rounds=args.max_rounds,
            max_forward_bytes=args.max_forward_bytes,
            blocks_per_chunk=4,
        )
    finally:
        link.close()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    # 计算目标单元首轮与终轮的画质提升
    if mode == MODE_FRAME_2D:
        unit_frame_indices = [target_unit]
        showcase_idx = target_unit
    else:
        unit_frame_indices = [target_unit * 4 + k for k in range(4)]
        showcase_idx = target_unit * 4 + 1

    unit_orig_frames = [aligned[i] for i in unit_frame_indices]
    unit_full_frames = [full_recon[i] for i in unit_frame_indices]
    r0_only_img = loop_res["round_images"][0][1]
    final_frames = loop_res["final_target_frames"]

    # 对齐评估：单代表帧（Round 0 vs Final vs Full）与整目标单元（Final vs Full）
    local_show = 1 if len(unit_orig_frames) == 4 else 0
    m_r0_show = _metrics_full_and_roi([unit_orig_frames[local_show]], [r0_only_img], [0], roi_box)
    m_final_unit = _metrics_full_and_roi(unit_orig_frames, final_frames, list(range(len(unit_orig_frames))), roi_box)
    m_full_unit = _metrics_full_and_roi(unit_orig_frames, unit_full_frames, list(range(len(unit_orig_frames))), roi_box)

    _save_evolution_sheet(aligned[showcase_idx], loop_res["round_images"], full_recon[showcase_idx], out_dir / "closed_loop_evolution.png")
    if loop_res["som_snapshots"]:
        loop_res["som_snapshots"][0][1].save(out_dir / "set_of_mark_round1.png")
        loop_res["som_snapshots"][-1][1].save(out_dir / "set_of_mark_final.png")

    link_stat = link.summary()
    total_wire = link_stat["tx_wire_bytes_total"] + link_stat["rx_feedback_wire_bytes"]
    duration_s = video_meta["covered_duration_s"]
    report = {
        "advisor": args.advisor,
        "mode": args.mode,
        "target_unit": target_unit,
        "roi_box": list(roi_box),
        "question": args.question,
        "video_meta": video_meta,
        "h264_same_frames_bytes": h264_bytes,
        "termination_reason": loop_res["termination_reason"],
        "final_answer": loop_res["final_answer"],
        "wall_clock_ms": round(wall_ms, 2),
        "udp_weak_link": link_stat,
        "total_wire_bytes_with_feedback": total_wire,
        "effective_wire_kbps": round((total_wire * 8.0) / (duration_s * 1000.0), 2),
        "vs_h264_saving_pct": round((1.0 - total_wire / h264_bytes) * 100.0, 2),
        "duplicate_blocks_ignored_at_rx": rx.duplicate_blocks_ignored,
        "quality_target_unit": {
            "round0_after_loss_showcase": m_r0_show,
            "final_after_closed_loop": m_final_unit,
            "full_100pct_upper_bound": m_full_unit,
        },
        "rounds": loop_res["rounds"],
    }
    (out_dir / "results_step3.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 阶段三 · 本机弱网 UDP 多轮定向补传闭环结果 ===")
    print(f"决策器: {args.advisor} | 模式: {args.mode} | 弱网设置: seed={args.seed}, loss={args.loss_rate*100:.0f}%, bw={args.bandwidth_kbps}kbps, delay={args.delay_ms}ms")
    print(f"终止原因: {loop_res['termination_reason']} | 轮次: {len(loop_res['rounds']) - 1} | 接收端重复块忽略: {rx.duplicate_blocks_ignored}")
    print(f"UDP 统计: 发送 {link_stat['tx_datagrams_sent']} 包 (丢弃 {link_stat['tx_datagrams_dropped']} 包) | 前向 {link_stat['tx_wire_bytes_total']} B + 反馈 {link_stat['rx_feedback_wire_bytes']} B = {total_wire} B (同口径 H.264 为 {h264_bytes} B，省 {report['vs_h264_saving_pct']:.1f}%)")
    print(f"模拟弱网传输耗时: {link_stat['simulated_total_network_ms']} ms | 实测本机总耗时(含GPU重建): {wall_ms:.1f} ms")
    print(f"目标单元画质演进 (全图/ROI PSNR): 首轮丢包后 {m_r0_show['full_psnr_db']:.2f}/{m_r0_show['roi_psnr_db']:.2f} dB -> 补传终止 {m_final_unit['full_psnr_db']:.2f}/{m_final_unit['roi_psnr_db']:.2f} dB (全量上限 {m_full_unit['full_psnr_db']:.2f}/{m_full_unit['roi_psnr_db']:.2f} dB)")
    print(f"结果已保存至: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
