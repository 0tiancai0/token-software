r"""步进式弱网 UDP 闭环会话驱动：供真实多模态 VLM（如子代理或人工交互）逐轮看图点名补传。

工作流（完全隔离真值，VLM 只能看到 som_round_k.png + question + missing_groups）：
1. init：编码视频，经真实本机双端口 UDP（含固定种子 15% 丢包）发送强保护锚点 + Tier-0 分片，
   在接收端用 R3 解码首轮画面并生成 som_round_1.png，保存会话状态。
2. step：传入外部 VLM 返回的严格 JSON（{"confident", "answer", "need_groups"}）；
   - 若 confident=True 或无有效新块，自动终止并导出多轮演进图与完整评测 JSON；
   - 否则经真实本机 UDP 发送 EF01 反馈与 EV02 增量分片（继续受 15% 弱网丢包约束），
     接收端原地拼合重绘，生成下一轮 som_round_{k+1}.png。
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .feedback_policy import build_vlm_prompt, render_set_of_mark_grid
from .generate_sample_video import _encode_frames_to_mp4
from .latent_restore import decode_unit_r3
from .spatial_tiling import build_tile_layout, score_and_tier_units
from .step1_compare_ab import sample_video_frames
from .step3_closed_loop_udp import DatagramLog, WeakUDPLink
from .tiered_packet import ReceiverSession, SenderSession
from .video_codec import Emu3VideoCodec
from .video_packet import MODE_CLIP_3D_INDEP, MODE_FRAME_2D


def _frame_metrics(orig: Image.Image, recon: Image.Image) -> dict[str, float]:
    a = np.asarray(orig.convert("RGB"), dtype=np.uint8)
    b = np.asarray(recon.convert("RGB"), dtype=np.uint8)
    return {
        "psnr_db": round(float(peak_signal_noise_ratio(a, b, data_range=255)), 3),
        "ssim": round(float(structural_similarity(a, b, channel_axis=2, data_range=255)), 4),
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
    top_h = 34
    sheet = Image.new("RGB", (len(panels) * (w + pad) + pad, top_h + h + pad), (246, 248, 252))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, img) in enumerate(panels):
        x = pad + i * (w + pad)
        for li, ln in enumerate(label.split("\n")[:2]):
            draw.text((x + 2, 4 + li * 13), ln, fill=(22, 28, 38), font=font)
        sheet.paste(img, (x, top_h))
    sheet.save(out_path)


def _export_to_inbox(src: Path, inbox_dir: Path | None, name: str) -> Path:
    if inbox_dir is None:
        return src
    inbox_dir.mkdir(parents=True, exist_ok=True)
    dst = inbox_dir / name
    shutil.copy2(src, dst)
    return dst


def cmd_init(args: argparse.Namespace) -> None:
    mode = MODE_FRAME_2D if args.mode == "frame_2d" else MODE_CLIP_3D_INDEP
    sampled, video_meta = sample_video_frames(args.video, args.sample_fps, args.max_frames)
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

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    h264_path = out_dir / "baseline_h264_same_frames.mp4"
    _encode_frames_to_mp4(aligned, h264_path, fps=max(1, round(video_meta["effective_sample_fps"])), crf=23)
    h264_bytes = h264_path.stat().st_size

    tx = SenderSession(401, mode, layout, unit_metas, grids, plans, question=args.question)
    rx = ReceiverSession()
    link = WeakUDPLink(
        seed=args.seed,
        loss_rate=args.loss_rate,
        bandwidth_kbps=args.bandwidth_kbps,
        one_way_delay_ms=args.delay_ms,
    )

    try:
        anchor_pkt = tx.build_anchor_only_packet()
        delivered_anchor = link.send_tx_to_rx(anchor_pkt, kind="ANCHOR_STRONG", round_id=0, strong_protect=True)
        assert delivered_anchor is not None
        rx.apply_packet(delivered_anchor)

        tier0_pairs = [(u_idx, g) for u_idx, plan in enumerate(tx.tier_plans) for g in plan.tier0_groups]
        r0_chunks = tx.build_detail_chunk_packets(
            tier0_pairs, round_id=0, blocks_per_chunk=4, count_as_initial=True
        )
        r0_dropped: list[tuple[int, int]] = []
        r0_delivered: list[tuple[int, int]] = []
        for raw_chunk, sub_pairs in r0_chunks:
            delivered = link.send_tx_to_rx(raw_chunk, kind="DETAIL_CHUNK", round_id=0, strong_protect=False)
            if delivered is None:
                r0_dropped.extend(sub_pairs)
            else:
                rx.apply_packet(delivered)
                tx.mark_acked(sub_pairs)
                r0_delivered.extend(sub_pairs)
        rng_state = link.rng.getstate()
        udp_logs = list(link.logs)
        udp_seq = link._seq
        link_summary = link.summary()
    finally:
        link.close()

    cur_frames = decode_unit_r3(
        codec, layout, rx.anchors[target_unit], rx.received_details.get(target_unit, {}), emb, mode
    )
    local_show = 1 if len(cur_frames) == 4 else 0
    showcase_idx = target_unit if mode == MODE_FRAME_2D else (target_unit * 4 + 1)
    r0_img = cur_frames[local_show]
    r0_img.save(out_dir / "recon_round_0.png")

    received_target = set(rx.received_details.get(target_unit, {}).keys())
    missing_target = [g for g in range(layout.num_groups) if g not in received_target]
    som_path = out_dir / "som_round_1.png"
    render_set_of_mark_grid(r0_img, layout, received_target).save(som_path)
    inbox_som = _export_to_inbox(som_path, args.inbox_dir, f"{out_dir.name}_som_round_1.png")

    m_r0 = _frame_metrics(aligned[showcase_idx], r0_img)
    m_full = _frame_metrics(aligned[showcase_idx], full_recon[showcase_idx])

    state = {
        "mode": mode,
        "mode_name": args.mode,
        "device": args.device,
        "question": args.question,
        "target_unit": target_unit,
        "showcase_idx": showcase_idx,
        "local_show": local_show,
        "max_rounds": args.max_rounds,
        "max_pick": args.max_pick,
        "seed": args.seed,
        "loss_rate": args.loss_rate,
        "bandwidth_kbps": args.bandwidth_kbps,
        "delay_ms": args.delay_ms,
        "video_meta": video_meta,
        "h264_bytes": h264_bytes,
        "layout": layout,
        "tx": tx,
        "rx": rx,
        "rng_state": rng_state,
        "udp_logs": udp_logs,
        "udp_seq": udp_seq,
        "aligned_showcase": aligned[showcase_idx],
        "full_showcase": full_recon[showcase_idx],
        "current_showcase": r0_img,
        "round_id": 1,
        "round_images": [(f"R0 Loss {len(r0_dropped)} blk\n{m_r0['psnr_db']:.2f}dB", r0_img)],
        "rounds": [
            {
                "round_id": 0,
                "event": "initial_tier0_udp",
                "delivered_blocks_count": len(r0_delivered),
                "dropped_blocks_count": len(r0_dropped),
                "coverage": rx.coverage_stats(),
                "showcase_metrics": m_r0,
                "tx_wire_bytes_cum": link_summary["tx_wire_bytes_total"],
                "rx_feedback_bytes_cum": link_summary["rx_feedback_wire_bytes"],
            }
        ],
        "m_full": m_full,
        "inbox_dir": str(args.inbox_dir) if args.inbox_dir else None,
    }
    with (out_dir / "session_state.pkl").open("wb") as f:
        pickle.dump(state, f)

    prompt = build_vlm_prompt(args.question, missing_target, max_pick=args.max_pick)
    (out_dir / "prompt_round_1.txt").write_text(prompt, encoding="utf-8")

    out_info = {
        "done": False,
        "round_id": 1,
        "som_image_path": str(inbox_som.resolve()),
        "question": args.question,
        "received_groups": sorted(received_target),
        "missing_groups": missing_target,
        "max_pick": args.max_pick,
        "dropped_r0_blocks": len(r0_dropped),
        "tx_wire_bytes_cum": link_summary["tx_wire_bytes_total"],
        "showcase_metrics_r0": m_r0,
        "showcase_metrics_full": m_full,
    }
    print(json.dumps(out_info, ensure_ascii=False, indent=2))


def _finalize(state: dict, out_dir: Path, termination_reason: str, final_answer: str) -> dict:
    link = WeakUDPLink(
        seed=state["seed"],
        loss_rate=state["loss_rate"],
        bandwidth_kbps=state["bandwidth_kbps"],
        one_way_delay_ms=state["delay_ms"],
    )
    link.logs = state["udp_logs"]
    link.close()
    link_stat = link.summary()

    _save_evolution_sheet(
        state["aligned_showcase"],
        state["round_images"],
        state["full_showcase"],
        out_dir / "closed_loop_evolution.png",
    )

    total_wire = link_stat["tx_wire_bytes_total"] + link_stat["rx_feedback_wire_bytes"]
    h264_bytes = state["h264_bytes"]
    duration_s = state["video_meta"]["covered_duration_s"]
    final_metrics = _frame_metrics(state["aligned_showcase"], state["current_showcase"])

    report = {
        "advisor": "antigravity_blind_vlm_subagent",
        "mode": state["mode_name"],
        "target_unit": state["target_unit"],
        "question": state["question"],
        "termination_reason": termination_reason,
        "final_answer": final_answer,
        "h264_same_frames_bytes": h264_bytes,
        "udp_weak_link": link_stat,
        "total_wire_bytes_with_feedback": total_wire,
        "effective_wire_kbps": round((total_wire * 8.0) / (duration_s * 1000.0), 2),
        "vs_h264_saving_pct": round((1.0 - total_wire / h264_bytes) * 100.0, 2),
        "duplicate_blocks_ignored_at_rx": state["rx"].duplicate_blocks_ignored,
        "showcase_metrics_r0": state["rounds"][0]["showcase_metrics"],
        "showcase_metrics_final": final_metrics,
        "showcase_metrics_full": state["m_full"],
        "rounds": state["rounds"],
    }
    (out_dir / "results_real_vlm.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def cmd_step(args: argparse.Namespace) -> None:
    out_dir = args.session_dir
    with (out_dir / "session_state.pkl").open("rb") as f:
        state = pickle.load(f)

    if args.decision_file:
        raw_dec = json.loads(args.decision_file.read_text(encoding="utf-8"))
    else:
        raw_dec = json.loads(args.decision_json)

    tx: SenderSession = state["tx"]
    rx: ReceiverSession = state["rx"]
    layout = state["layout"]
    target_unit = state["target_unit"]
    r_id = state["round_id"]

    received_target = set(rx.received_details.get(target_unit, {}).keys())
    missing_target = [g for g in range(layout.num_groups) if g not in received_target]
    missing_set = set(missing_target)

    confident = bool(raw_dec.get("confident", False))
    answer = str(raw_dec.get("answer", ""))
    raw_groups = raw_dec.get("need_groups", [])
    valid_groups: list[int] = []
    for g in raw_groups:
        if isinstance(g, int) and g in missing_set and g not in valid_groups:
            valid_groups.append(g)
        if len(valid_groups) >= state["max_pick"]:
            break

    # 保存带 VLM 本轮点名高亮（蓝色 +id）的 Set-of-Mark 快照
    render_set_of_mark_grid(state["current_showcase"], layout, received_target, set(valid_groups)).save(
        out_dir / f"som_round_{r_id}_selected.png"
    )

    if confident or not valid_groups:
        reason = "vlm_confident_stop" if confident else "vlm_empty_request_stop"
        state["rounds"].append(
            {
                "round_id": r_id,
                "event": "terminated_by_vlm",
                "reason": reason,
                "vlm_confident": confident,
                "vlm_answer": answer,
                "vlm_raw_need_groups": raw_groups,
                "coverage": rx.coverage_stats(),
            }
        )
        report = _finalize(state, out_dir, reason, answer)
        print(json.dumps({"done": True, "report": report}, ensure_ascii=False, indent=2))
        return

    # 恢复有损 UDP 链路状态，真实走一轮 EF01 -> EV02 DELTA 分片收发
    link = WeakUDPLink(
        seed=state["seed"],
        loss_rate=state["loss_rate"],
        bandwidth_kbps=state["bandwidth_kbps"],
        one_way_delay_ms=state["delay_ms"],
    )
    link.rng.setstate(state["rng_state"])
    link.logs = list(state["udp_logs"])
    link._seq = state["udp_seq"]

    try:
        need_pairs = [(target_unit, g) for g in valid_groups]
        ef01 = rx.build_feedback_for_targets(need_pairs, round_id=r_id)
        assert ef01 is not None
        delivered_ef = link.send_rx_to_tx(ef01, round_id=r_id, strong_protect=True)
        assert delivered_ef is not None

        res = tx.handle_feedback(delivered_ef, allow_resend_unacked=True)
        tx.forward_bytes_retransmit -= len(res.packet_bytes) if res.packet_bytes else 0
        delta_chunks = tx.build_detail_chunk_packets(
            res.sent_blocks, round_id=r_id, blocks_per_chunk=4, count_as_initial=False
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

        state["rng_state"] = link.rng.getstate()
        state["udp_logs"] = list(link.logs)
        state["udp_seq"] = link._seq
        link_summary = link.summary()
    finally:
        link.close()

    codec = Emu3VideoCodec(device=state["device"])
    emb = codec.model.quantize.embedding.weight.detach().float().cpu().numpy()
    cur_frames = decode_unit_r3(
        codec, layout, rx.anchors[target_unit], rx.received_details.get(target_unit, {}), emb, state["mode"]
    )
    new_img = cur_frames[state["local_show"]]
    new_img.save(out_dir / f"recon_round_{r_id}.png")
    state["current_showcase"] = new_img

    m_now = _frame_metrics(state["aligned_showcase"], new_img)
    state["round_images"].append((f"After R{r_id} (+{len(r_delivered)} blk)\n{m_now['psnr_db']:.2f}dB", new_img))
    state["rounds"].append(
        {
            "round_id": r_id,
            "event": "vlm_retransmit_round",
            "vlm_confident": confident,
            "vlm_answer": answer,
            "vlm_raw_need_groups": raw_groups,
            "valid_need_groups": valid_groups,
            "feedback_bytes": len(ef01),
            "delivered_blocks": r_delivered,
            "dropped_in_transit": r_dropped,
            "recovered_lost_blocks": res.recovered_lost_blocks,
            "skipped_duplicate": res.skipped_duplicate,
            "rejected_invalid": res.rejected_invalid,
            "coverage": rx.coverage_stats(),
            "showcase_metrics": m_now,
            "tx_wire_bytes_cum": link_summary["tx_wire_bytes_total"],
            "rx_feedback_bytes_cum": link_summary["rx_feedback_wire_bytes"],
        }
    )

    next_r = r_id + 1
    state["round_id"] = next_r
    new_received = set(rx.received_details.get(target_unit, {}).keys())
    new_missing = [g for g in range(layout.num_groups) if g not in new_received]

    inbox_dir = Path(state["inbox_dir"]) if state["inbox_dir"] else None
    som_next = out_dir / f"som_round_{next_r}.png"
    render_set_of_mark_grid(new_img, layout, new_received).save(som_next)
    inbox_som = _export_to_inbox(som_next, inbox_dir, f"{out_dir.name}_som_round_{next_r}.png")

    with (out_dir / "session_state.pkl").open("wb") as f:
        pickle.dump(state, f)

    if r_id >= state["max_rounds"]:
        # 达到最大补传轮次：再给外部一次最终看图作答机会（标注 final_answer_only=True）
        print(
            json.dumps(
                {
                    "done": False,
                    "final_answer_only": True,
                    "round_id": next_r,
                    "som_image_path": str(inbox_som.resolve()),
                    "question": state["question"],
                    "received_groups": sorted(new_received),
                    "missing_groups": new_missing,
                    "delivered_blocks": r_delivered,
                    "dropped_in_transit": r_dropped,
                    "showcase_metrics": m_now,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    print(
        json.dumps(
            {
                "done": False,
                "final_answer_only": False,
                "round_id": next_r,
                "som_image_path": str(inbox_som.resolve()),
                "question": state["question"],
                "received_groups": sorted(new_received),
                "missing_groups": new_missing,
                "max_pick": state["max_pick"],
                "delivered_blocks": r_delivered,
                "dropped_in_transit": r_dropped,
                "tx_wire_bytes_cum": link_summary["tx_wire_bytes_total"],
                "showcase_metrics": m_now,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--video", type=Path, required=True)
    p_init.add_argument("--mode", choices=["frame_2d", "clip_3d"], default="clip_3d")
    p_init.add_argument("--sample-fps", type=float, default=10.0)
    p_init.add_argument("--max-frames", type=int, default=16)
    p_init.add_argument("--size", type=int, default=256)
    p_init.add_argument("--target-blocks", type=int, default=48)
    p_init.add_argument("--tier0-ratio", type=float, default=0.30)
    p_init.add_argument("--target-unit", type=int, default=2)
    p_init.add_argument("--question", type=str, required=True)
    p_init.add_argument("--max-rounds", type=int, default=3)
    p_init.add_argument("--max-pick", type=int, default=8)
    p_init.add_argument("--seed", type=int, default=42)
    p_init.add_argument("--loss-rate", type=float, default=0.15)
    p_init.add_argument("--bandwidth-kbps", type=float, default=50.0)
    p_init.add_argument("--delay-ms", type=float, default=80.0)
    p_init.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_init.add_argument("--out", type=Path, required=True)
    p_init.add_argument("--inbox-dir", type=Path, default=None)

    p_step = sub.add_parser("step")
    p_step.add_argument("--session-dir", type=Path, required=True)
    p_step.add_argument("--decision-json", type=str, default="")
    p_step.add_argument("--decision-file", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "init":
        cmd_init(args)
    else:
        cmd_step(args)


if __name__ == "__main__":
    main()
