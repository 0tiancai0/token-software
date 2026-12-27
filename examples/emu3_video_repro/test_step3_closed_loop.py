"""阶段三单元测试：L1 锚点不确定性自动选块、L2 Set-of-Mark VLM 适配、弱网 UDP 丢包恢复与三种闭环终止条件。"""

import unittest

import numpy as np
from PIL import Image

from examples.emu3_video_repro.feedback_policy import (
    MockSetOfMarkVLM,
    SetOfMarkVLMAdvisor,
    UncertaintyAdvisor,
    render_set_of_mark_grid,
)
from examples.emu3_video_repro.spatial_tiling import build_tile_layout, score_and_tier_units
from examples.emu3_video_repro.step3_closed_loop_udp import WeakUDPLink, run_udp_closed_loop
from examples.emu3_video_repro.tiered_packet import (
    FeedbackRequest,
    ReceiverSession,
    SenderSession,
    pack_ef01,
)
from examples.emu3_video_repro.video_packet import MODE_FRAME_2D


def _dummy_decode(_rx: ReceiverSession, _u: int) -> list[Image.Image]:
    return [Image.new("RGB", (48, 64), (120, 130, 140))]


class Stage3ClosedLoopTests(unittest.TestCase):
    def _build_fixture(self):
        layout = build_tile_layout(8, 6, tile_rows=4, tile_cols=3)  # 12 块，每块 2x2
        rng = np.random.default_rng(123)
        emb = rng.normal(size=(64, 4)).astype(np.float32)
        # 人为制造高反差区（块 4, 5, 7, 8）和平坦区（其余块全用 0）
        emb[0] = [0.0, 0.0, 0.0, 0.0]
        emb[10] = [8.0, 0.0, 0.0, 0.0]
        emb[11] = [0.0, 8.0, 0.0, 0.0]

        g0 = [[0 for _ in range(6)] for _ in range(8)]
        for r in range(2, 6):
            for c in range(2, 6):
                g0[r][c] = 10 if (r + c) % 2 == 0 else 11
        grids = [g0]
        metas = [(0, 0, 0, 0)]
        plans = score_and_tier_units(grids, emb, layout, tier0_ratio=0.35, tier1_cum_ratio=0.70)
        return layout, emb, grids, metas, plans

    def test_l1_uncertainty_udp_recovers_packet_loss_and_terminates(self):
        layout, emb, grids, metas, plans = self._build_fixture()
        tx = SenderSession(501, MODE_FRAME_2D, layout, metas, grids, plans, question="测试 L1")
        rx = ReceiverSession()
        link = WeakUDPLink(seed=7, loss_rate=0.35, bandwidth_kbps=50.0, one_way_delay_ms=40.0)
        advisor = UncertaintyAdvisor(emb, top_k_per_round=3, min_uncertainty=0.10)
        try:
            res = run_udp_closed_loop(
                tx, rx, link, advisor, _dummy_decode, target_unit=0, max_rounds=4, blocks_per_chunk=2
            )
        finally:
            link.close()
        self.assertGreaterEqual(len(res["rounds"]), 2)
        self.assertEqual(rx.duplicate_blocks_ignored, 0)
        self.assertGreater(link.summary()["tx_datagrams_sent"], 1)

    def test_l2_mock_vlm_terminates_when_confident_and_renders_som(self):
        layout, emb, grids, metas, plans = self._build_fixture()
        target_groups = [4, 5, 7, 8]
        tx = SenderSession(502, MODE_FRAME_2D, layout, metas, grids, plans, question="测试 L2")
        rx = ReceiverSession()
        link = WeakUDPLink(seed=11, loss_rate=0.0, bandwidth_kbps=50.0, one_way_delay_ms=40.0)
        advisor = SetOfMarkVLMAdvisor(MockSetOfMarkVLM(target_groups, max_pick_per_round=2), max_pick_per_round=2)
        try:
            res = run_udp_closed_loop(
                tx, rx, link, advisor, _dummy_decode, target_unit=0, max_rounds=5, blocks_per_chunk=2
            )
        finally:
            link.close()
        self.assertEqual(res["termination_reason"], "vlm_confident_stop")
        for g in target_groups:
            self.assertIn(g, rx.received_details[0])
        self.assertTrue(len(res["som_snapshots"]) >= 1)
        som = render_set_of_mark_grid(Image.new("RGB", (48, 64)), layout, {0, 1}, {4})
        self.assertEqual(som.size, (144, 192))

    def test_budget_exhausted_termination_and_acked_zero_duplicate(self):
        layout, emb, grids, metas, plans = self._build_fixture()
        tx = SenderSession(503, MODE_FRAME_2D, layout, metas, grids, plans, question="预算耗尽测试")
        rx = ReceiverSession()
        # 给一个极低硬预算上限，触发首轮后即刻因预算不足终止
        link = WeakUDPLink(seed=1, loss_rate=0.0, bandwidth_kbps=50.0, one_way_delay_ms=40.0)
        advisor = SetOfMarkVLMAdvisor(MockSetOfMarkVLM(list(range(layout.num_groups)), max_pick_per_round=6))
        try:
            res = run_udp_closed_loop(
                tx, rx, link, advisor, _dummy_decode, target_unit=0, max_rounds=3, max_forward_bytes=120
            )
        finally:
            link.close()
        self.assertEqual(res["termination_reason"], "budget_exhausted")

        # 已 ack 块在 allow_resend_unacked=True 下依然严禁重复补发
        acked_sample = next(iter(tx.acked_blocks))
        dup_ef = pack_ef01(FeedbackRequest(503, 9, (acked_sample,)))
        dup_res = tx.handle_feedback(dup_ef, allow_resend_unacked=True)
        self.assertIsNone(dup_res.packet_bytes)
        self.assertEqual(dup_res.skipped_duplicate, [acked_sample])


if __name__ == "__main__":
    unittest.main()
