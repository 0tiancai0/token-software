"""阶段二核心逻辑单元测试：横/竖屏分块、4D 嵌入打分、潜空间插值与 EV02/EF01 零重复补传。"""

import unittest

import numpy as np

from examples.emu3_video_repro.latent_restore import complete_grid_r1_anchor_fill, interpolate_latent_r3
from examples.emu3_video_repro.spatial_tiling import (
    build_tile_layout,
    extract_anchors_and_details,
    score_and_tier_units,
)
from examples.emu3_video_repro.tiered_packet import (
    FeedbackRequest,
    ReceiverSession,
    SenderSession,
    pack_ef01,
    unpack_ef01,
    unpack_ev02,
)
from examples.emu3_video_repro.video_packet import MODE_CLIP_3D_INDEP, MODE_FRAME_2D


class Stage2TilingAndProtocolTests(unittest.TestCase):
    def test_layout_covers_all_cells_for_various_aspect_ratios(self):
        for rows, cols, expected_blocks in ((32, 18, 48), (18, 32, 48), (24, 24, 36), (25, 19, None)):
            layout = build_tile_layout(rows, cols, target_blocks=48)
            if expected_blocks is not None:
                self.assertEqual(layout.num_groups, expected_blocks)
            seen = set()
            for t in layout.tiles:
                self.assertTrue(t.r0 <= t.anchor_pos[0] < t.r1)
                self.assertTrue(t.c0 <= t.anchor_pos[1] < t.c1)
                block_cells = {t.anchor_pos} | set(t.detail_positions)
                self.assertEqual(len(block_cells), t.num_tokens)
                self.assertFalse(seen & block_cells)
                seen |= block_cells
            self.assertEqual(len(seen), rows * cols)

    def test_embedding_scoring_prefers_complex_and_changed_blocks(self):
        # 构造 4x4 网格分为 2x2=4 块（每块 2x2）
        layout = build_tile_layout(4, 4, tile_rows=2, tile_cols=2)
        emb = np.zeros((16, 4), dtype=np.float32)
        emb[0] = [0.0, 0.0, 0.0, 0.0]   # 平坦背景向量
        emb[1] = [5.0, 0.0, 0.0, 0.0]   # 高对比边缘向量
        emb[2] = [0.0, 8.0, 0.0, 0.0]   # 运动变化向量

        # Unit 0: 块 3 (右下 2x2) 有高对比纹理，其余 3 块全为 0
        g0 = [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 1],
        ]
        # Unit 1: 块 0 (左上 2x2) 发生剧烈时序变化（全变成 2），其余保持原样
        g1 = [
            [2, 2, 0, 0],
            [2, 2, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 1],
        ]
        plans = score_and_tier_units([g0, g1], emb, layout, tier0_ratio=0.50, tier1_cum_ratio=0.75)
        self.assertGreater(plans[0].spatial_scores[3], plans[0].spatial_scores[0])
        self.assertIn(3, plans[0].tier0_groups)
        self.assertGreater(plans[1].temporal_scores[0], plans[1].temporal_scores[1])

    def test_r3_latent_interpolation_exact_when_full_and_preserves_known(self):
        layout = build_tile_layout(4, 4, tile_rows=2, tile_cols=2)
        rng = np.random.default_rng(7)
        emb = rng.normal(size=(32, 4)).astype(np.float32)
        grid = [[r * 4 + c for c in range(4)] for r in range(4)]
        anc, det = extract_anchors_and_details(grid, layout)

        # 全量到达时应与查表逐元素完全一致
        full_lat = interpolate_latent_r3(layout, anc, det, emb)
        expected = emb[np.asarray(grid)]
        np.testing.assert_allclose(full_lat, expected, atol=0.0, rtol=0.0)

        # 仅保留块 0 细节时，所有锚点与块 0 细节向量应严格保持不变
        part_lat = interpolate_latent_r3(layout, anc, {0: det[0]}, emb)
        for t in layout.tiles:
            ar, ac = t.anchor_pos
            np.testing.assert_allclose(part_lat[ar, ac], expected[ar, ac], atol=0.0, rtol=0.0)
        for r, c in layout.tiles[0].detail_positions:
            np.testing.assert_allclose(part_lat[r, c], expected[r, c], atol=0.0, rtol=0.0)

        # R1 锚点填补应返回合法整数网格
        r1_grid = complete_grid_r1_anchor_fill(layout, anc, {0: det[0]})
        self.assertEqual(len(r1_grid), 4)
        self.assertEqual(r1_grid[3][3], anc[3])

    def test_ev02_ef01_zero_duplicate_retransmit_and_fault_handling(self):
        layout = build_tile_layout(8, 6, tile_rows=2, tile_cols=2)  # 4 块
        emb = np.arange(100 * 4, dtype=np.float32).reshape(100, 4)
        grids = [
            [[(u * 10 + r * 6 + c) % 100 for c in range(6)] for r in range(8)]
            for u in range(2)
        ]
        metas = [(0, 3, 0, 300), (4, 7, 400, 700)]
        plans = score_and_tier_units(grids, emb, layout, tier0_ratio=0.35, tier1_cum_ratio=0.70)

        tx = SenderSession(77, MODE_CLIP_3D_INDEP, layout, metas, grids, plans, question="测试问题")
        rx = ReceiverSession()

        init_bin = tx.build_initial_packet(max_tier=0)
        parsed_init = unpack_ev02(init_bin)
        self.assertEqual(parsed_init.task_id, 77)
        self.assertEqual(parsed_init.question, "测试问题")
        rx.apply_packet(init_bin)

        # 损坏 CRC 应被拦截
        with self.assertRaises(ValueError):
            unpack_ev02(init_bin[:-1] + bytes([init_bin[-1] ^ 0xFF]))

        # 请求整个 unit 1 的全部 4 块，只应补发尚未收到的块
        ef1 = rx.build_feedback_for_targets([(1, 0), (1, 1), (1, 2), (1, 3)], round_id=1)
        self.assertIsNotNone(ef1)
        req_parsed = unpack_ef01(ef1)
        self.assertEqual(req_parsed.round_id, 1)
        res = tx.handle_feedback(ef1)
        self.assertIsNotNone(res.packet_bytes)
        self.assertFalse(res.skipped_duplicate)
        self.assertFalse(res.rejected_invalid)
        rx.apply_packet(res.packet_bytes)

        # 再次请求相同目标 -> 接收端直接终止返回 None
        self.assertIsNone(rx.build_feedback_for_targets([(1, 0), (1, 1), (1, 2), (1, 3)], round_id=2))

        # 恶意混合重复 + 越界请求 -> 发送端零发送并明确记录
        bad_ef = pack_ef01(FeedbackRequest(77, 3, ((1, 0), (1, 99), (5, 0))))
        bad_res = tx.handle_feedback(bad_ef)
        self.assertIsNone(bad_res.packet_bytes)
        self.assertEqual(bad_res.skipped_duplicate, [(1, 0)])
        self.assertEqual(bad_res.rejected_invalid, [(1, 99), (5, 0)])

        # 确认 task_id 不匹配时发送端拒绝
        wrong_task_ef = pack_ef01(FeedbackRequest(999, 1, ((0, 0),)))
        with self.assertRaises(ValueError):
            tx.handle_feedback(wrong_task_ef)


if __name__ == "__main__":
    unittest.main()
