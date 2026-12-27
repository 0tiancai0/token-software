"""弱网分级视频包 EV02 与定向补传反馈包 EF01，以及收发双端零重复状态机。

对齐 docs/contracts/token_schema.md 五项契约要求：
1. 任务/分组追溯：task_id + unit_idx + group_id + round_id + 帧号/时间戳区间。
2. 轻量描述符：模态固定为视频 Emu3 VQ，显式携带 mode、temporal_factor、rows/cols、tile_rows/tile_cols。
3. 筛选与发送顺序：每块显式携带 tier (0/1/2)，首包先发全部强保护锚点 + Tier-0 高价值块。
4. 定向补传与容错：接收端只发极简 EF01 缺失列表；发送端过滤重复请求与越界 ID，保证零重复发送。
5. 通信开销账本：严格区分前向首包字节、前向补传字节与反向反馈字节，均以应用层实际字节数计量。
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

from .spatial_tiling import TileLayout, UnitTierPlan, extract_anchors_and_details
from .video_packet import CODEBOOK_SIZE, MAX_SIDE, MODE_CLIP_3D_INDEP, MODE_FRAME_2D

EV02_MAGIC = b"EV02"
EF01_MAGIC = b"EF01"

PKT_INITIAL_TIER0 = 1
PKT_DELTA_RETRANSMIT = 2

EV02_HEADER = struct.Struct(">4sIBBBBHHBBH")  # 20 bytes
UNIT_ANCHOR_META = struct.Struct(">HIIII")   # 18 bytes
BLOCK_HEADER = struct.Struct(">HHBH")        # 7 bytes: unit_idx, group_id, tier, num_tokens
COUNT_U16 = struct.Struct(">H")              # 2 bytes
CRC32_STRUCT = struct.Struct(">I")           # 4 bytes

EF01_HEADER = struct.Struct(">4sIBH")        # 11 bytes: magic, task_id, round_id, num_reqs
EF01_ITEM = struct.Struct(">HH")             # 4 bytes: unit_idx, group_id


@dataclass(frozen=True)
class UnitHeaderAnchors:
    unit_idx: int
    start_frame_idx: int
    end_frame_idx: int
    start_ts_ms: int
    end_ts_ms: int
    anchors: tuple[int, ...]


@dataclass(frozen=True)
class DetailBlockPayload:
    unit_idx: int
    group_id: int
    tier: int
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class TieredVideoPacket:
    task_id: int
    pkt_type: int
    mode: int
    temporal_factor: int
    round_id: int
    rows: int
    cols: int
    tile_rows: int
    tile_cols: int
    unit_anchors: tuple[UnitHeaderAnchors, ...]
    detail_blocks: tuple[DetailBlockPayload, ...]
    question: str = ""


@dataclass(frozen=True)
class FeedbackRequest:
    task_id: int
    round_id: int
    missing_blocks: tuple[tuple[int, int], ...]  # ((unit_idx, group_id), ...)


def _check_uint(val: int, bits: int, name: str) -> None:
    if type(val) is not int or not (0 <= val < (1 << bits)):
        raise ValueError(f"{name} 必须是 {bits} 位无符号整数，实际为 {val!r}")


def pack_ev02(pkt: TieredVideoPacket) -> bytes:
    """将分级前向包序列化为 EV02 二进制字节流。"""
    _check_uint(pkt.task_id, 32, "task_id")
    if pkt.pkt_type not in (PKT_INITIAL_TIER0, PKT_DELTA_RETRANSMIT):
        raise ValueError(f"无效 EV02 包类型: {pkt.pkt_type}")
    if pkt.mode not in (MODE_FRAME_2D, MODE_CLIP_3D_INDEP):
        raise ValueError(f"EV02 仅支持 mode=1(frame_2d) 或 2(clip_3d_indep)，实际为 {pkt.mode}")
    expected_tf = 1 if pkt.mode == MODE_FRAME_2D else 4
    if pkt.temporal_factor != expected_tf:
        raise ValueError(f"temporal_factor={pkt.temporal_factor} 与 mode={pkt.mode} 不匹配")
    _check_uint(pkt.round_id, 8, "round_id")
    if not (1 <= pkt.rows <= MAX_SIDE and 1 <= pkt.cols <= MAX_SIDE):
        raise ValueError(f"网格尺寸无效: {pkt.rows}x{pkt.cols}")
    if not (1 <= pkt.tile_rows <= pkt.rows and 1 <= pkt.tile_cols <= pkt.cols):
        raise ValueError(f"分块尺寸无效: {pkt.tile_rows}x{pkt.tile_cols}")

    num_groups = pkt.tile_rows * pkt.tile_cols
    if pkt.pkt_type == PKT_INITIAL_TIER0 and not pkt.unit_anchors:
        raise ValueError("首包 INITIAL_TIER0 必须包含至少一个单元的锚点")
    if pkt.pkt_type == PKT_DELTA_RETRANSMIT and pkt.unit_anchors:
        raise ValueError("补传包 DELTA_RETRANSMIT 不应重复携带锚点")
    if pkt.pkt_type == PKT_DELTA_RETRANSMIT and pkt.question:
        raise ValueError("补传包 DELTA_RETRANSMIT 不应重复携带问题文本")

    chunks = [
        EV02_HEADER.pack(
            EV02_MAGIC,
            pkt.task_id,
            pkt.pkt_type,
            pkt.mode,
            pkt.temporal_factor,
            pkt.round_id,
            pkt.rows,
            pkt.cols,
            pkt.tile_rows,
            pkt.tile_cols,
            len(pkt.unit_anchors),
        )
    ]

    for idx, ua in enumerate(pkt.unit_anchors):
        if ua.unit_idx != idx:
            raise ValueError(f"锚点单元编号必须从 0 递增，期望 {idx}，实际 {ua.unit_idx}")
        if ua.end_frame_idx < ua.start_frame_idx or ua.end_ts_ms < ua.start_ts_ms:
            raise ValueError(f"单元 {ua.unit_idx} 时间范围无效")
        if len(ua.anchors) != num_groups:
            raise ValueError(f"单元 {ua.unit_idx} 锚点数 {len(ua.anchors)} 与分块数 {num_groups} 不匹配")
        if any(type(c) is not int or not (0 <= c < CODEBOOK_SIZE) for c in ua.anchors):
            raise ValueError(f"单元 {ua.unit_idx} 锚点 ID 超出码本范围")
        chunks.append(
            UNIT_ANCHOR_META.pack(
                ua.unit_idx, ua.start_frame_idx, ua.end_frame_idx, ua.start_ts_ms, ua.end_ts_ms
            )
        )
        chunks.append(struct.pack(f">{num_groups}H", *ua.anchors))

    chunks.append(COUNT_U16.pack(len(pkt.detail_blocks)))
    seen_pairs: set[tuple[int, int]] = set()
    for blk in pkt.detail_blocks:
        _check_uint(blk.unit_idx, 16, "unit_idx")
        _check_uint(blk.group_id, 16, "group_id")
        if blk.group_id >= num_groups:
            raise ValueError(f"细节块 group_id={blk.group_id} 越界 (0..{num_groups - 1})")
        if blk.tier not in (0, 1, 2):
            raise ValueError(f"无效 tier={blk.tier}")
        pair = (blk.unit_idx, blk.group_id)
        if pair in seen_pairs:
            raise ValueError(f"同一 EV02 包内出现重复块 {pair}")
        seen_pairs.add(pair)
        if any(type(c) is not int or not (0 <= c < CODEBOOK_SIZE) for c in blk.tokens):
            raise ValueError(f"细节块 {pair} 存在越界码本 ID")
        chunks.append(BLOCK_HEADER.pack(blk.unit_idx, blk.group_id, blk.tier, len(blk.tokens)))
        if blk.tokens:
            chunks.append(struct.pack(f">{len(blk.tokens)}H", *blk.tokens))

    q_bytes = pkt.question.encode("utf-8")
    if len(q_bytes) > 65535:
        raise ValueError("问题文本过长")
    chunks.append(COUNT_U16.pack(len(q_bytes)))
    if q_bytes:
        chunks.append(q_bytes)

    body = b"".join(chunks)
    return body + CRC32_STRUCT.pack(zlib.crc32(body) & 0xFFFFFFFF)


def unpack_ev02(data: bytes) -> TieredVideoPacket:
    """校验并反序列化 EV02 二进制字节流。"""
    min_len = EV02_HEADER.size + COUNT_U16.size * 2 + CRC32_STRUCT.size
    if len(data) < min_len:
        raise ValueError("EV02 数据包过短")
    body, crc = data[:-CRC32_STRUCT.size], data[-CRC32_STRUCT.size:]
    if CRC32_STRUCT.pack(zlib.crc32(body) & 0xFFFFFFFF) != crc:
        raise ValueError("EV02 CRC32 校验失败")

    (
        magic,
        task_id,
        pkt_type,
        mode,
        tf,
        round_id,
        rows,
        cols,
        tile_rows,
        tile_cols,
        num_units,
    ) = EV02_HEADER.unpack_from(body, 0)

    if magic != EV02_MAGIC:
        raise ValueError(f"EV02 魔数不匹配: {magic!r}")
    if pkt_type not in (PKT_INITIAL_TIER0, PKT_DELTA_RETRANSMIT):
        raise ValueError(f"无效 EV02 包类型: {pkt_type}")
    if mode not in (MODE_FRAME_2D, MODE_CLIP_3D_INDEP):
        raise ValueError(f"无效 EV02 模式: {mode}")
    expected_tf = 1 if mode == MODE_FRAME_2D else 4
    if tf != expected_tf:
        raise ValueError(f"temporal_factor 与 mode 不匹配: {tf} vs {mode}")
    if not (1 <= rows <= MAX_SIDE and 1 <= cols <= MAX_SIDE):
        raise ValueError(f"网格尺寸无效: {rows}x{cols}")
    if not (1 <= tile_rows <= rows and 1 <= tile_cols <= cols):
        raise ValueError(f"分块尺寸无效: {tile_rows}x{tile_cols}")

    num_groups = tile_rows * tile_cols
    offset = EV02_HEADER.size
    unit_anchors: list[UnitHeaderAnchors] = []
    anchor_bytes = num_groups * 2

    for idx in range(num_units):
        if offset + UNIT_ANCHOR_META.size + anchor_bytes > len(body):
            raise ValueError(f"单元 {idx} 锚点数据不完整")
        u_idx, sf, ef, st, et = UNIT_ANCHOR_META.unpack_from(body, offset)
        offset += UNIT_ANCHOR_META.size
        if u_idx != idx or ef < sf or et < st:
            raise ValueError(f"单元 {idx} 时间元数据非法")
        anc = struct.unpack_from(f">{num_groups}H", body, offset)
        offset += anchor_bytes
        if any(c >= CODEBOOK_SIZE for c in anc):
            raise ValueError(f"单元 {idx} 锚点 ID 越界")
        unit_anchors.append(UnitHeaderAnchors(u_idx, sf, ef, st, et, anc))

    if offset + COUNT_U16.size > len(body):
        raise ValueError("缺少细节块计数")
    (num_blocks,) = COUNT_U16.unpack_from(body, offset)
    offset += COUNT_U16.size

    blocks: list[DetailBlockPayload] = []
    seen_pairs: set[tuple[int, int]] = set()
    for b_i in range(num_blocks):
        if offset + BLOCK_HEADER.size > len(body):
            raise ValueError(f"细节块 {b_i} 包头不完整")
        u_idx, g_id, tier, n_tok = BLOCK_HEADER.unpack_from(body, offset)
        offset += BLOCK_HEADER.size
        if g_id >= num_groups or tier not in (0, 1, 2):
            raise ValueError(f"细节块 {b_i} 字段非法: g={g_id}, tier={tier}")
        pair = (u_idx, g_id)
        if pair in seen_pairs:
            raise ValueError(f"EV02 含重复细节块 {pair}")
        seen_pairs.add(pair)
        tok_bytes = n_tok * 2
        if offset + tok_bytes > len(body):
            raise ValueError(f"细节块 {pair} 载荷不完整")
        toks = struct.unpack_from(f">{n_tok}H", body, offset) if n_tok else ()
        offset += tok_bytes
        if any(c >= CODEBOOK_SIZE for c in toks):
            raise ValueError(f"细节块 {pair} Token ID 越界")
        blocks.append(DetailBlockPayload(u_idx, g_id, tier, toks))

    if offset + COUNT_U16.size > len(body):
        raise ValueError("缺少问题文本长度")
    (q_len,) = COUNT_U16.unpack_from(body, offset)
    offset += COUNT_U16.size
    if offset + q_len != len(body):
        raise ValueError("EV02 尾部存在截断或多余字节")
    question = body[offset : offset + q_len].decode("utf-8")

    return TieredVideoPacket(
        task_id=task_id,
        pkt_type=pkt_type,
        mode=mode,
        temporal_factor=tf,
        round_id=round_id,
        rows=rows,
        cols=cols,
        tile_rows=tile_rows,
        tile_cols=tile_cols,
        unit_anchors=tuple(unit_anchors),
        detail_blocks=tuple(blocks),
        question=question,
    )


def pack_ef01(req: FeedbackRequest) -> bytes:
    """将接收端缺失块列表打包为极简反向反馈包 EF01。"""
    _check_uint(req.task_id, 32, "task_id")
    _check_uint(req.round_id, 8, "round_id")
    if len(req.missing_blocks) > 65535:
        raise ValueError("反馈请求块数过多")
    chunks = [EF01_HEADER.pack(EF01_MAGIC, req.task_id, req.round_id, len(req.missing_blocks))]
    for u_idx, g_id in req.missing_blocks:
        _check_uint(u_idx, 16, "unit_idx")
        _check_uint(g_id, 16, "group_id")
        chunks.append(EF01_ITEM.pack(u_idx, g_id))
    body = b"".join(chunks)
    return body + CRC32_STRUCT.pack(zlib.crc32(body) & 0xFFFFFFFF)


def unpack_ef01(data: bytes) -> FeedbackRequest:
    """校验并解析 EF01 反向反馈包。"""
    if len(data) < EF01_HEADER.size + CRC32_STRUCT.size:
        raise ValueError("EF01 反馈包过短")
    body, crc = data[:-CRC32_STRUCT.size], data[-CRC32_STRUCT.size:]
    if CRC32_STRUCT.pack(zlib.crc32(body) & 0xFFFFFFFF) != crc:
        raise ValueError("EF01 CRC32 校验失败")
    magic, task_id, round_id, num_reqs = EF01_HEADER.unpack_from(body, 0)
    if magic != EF01_MAGIC:
        raise ValueError(f"EF01 魔数不匹配: {magic!r}")
    if EF01_HEADER.size + num_reqs * EF01_ITEM.size != len(body):
        raise ValueError("EF01 长度与请求项数不匹配")
    items = tuple(
        EF01_ITEM.unpack_from(body, EF01_HEADER.size + i * EF01_ITEM.size)
        for i in range(num_reqs)
    )
    return FeedbackRequest(task_id=task_id, round_id=round_id, missing_blocks=items)


@dataclass
class RetransmitResult:
    packet_bytes: bytes | None
    sent_blocks: list[tuple[int, int]]
    skipped_duplicate: list[tuple[int, int]]
    rejected_invalid: list[tuple[int, int]]
    deferred_by_budget: list[tuple[int, int]]
    recovered_lost_blocks: list[tuple[int, int]] = field(default_factory=list)


class SenderSession:
    """发送端弱网会话：管理分级发送、严格零重复补传与异常反馈过滤。"""

    def __init__(
        self,
        task_id: int,
        mode: int,
        layout: TileLayout,
        unit_metas: list[tuple[int, int, int, int]],  # (start_f, end_f, start_ts, end_ts)
        grids: list[list[list[int]]],
        tier_plans: list[UnitTierPlan],
        question: str = "",
    ) -> None:
        self.task_id = task_id
        self.mode = mode
        self.temporal_factor = 1 if mode == MODE_FRAME_2D else 4
        self.layout = layout
        self.question = question
        self.num_units = len(grids)
        self.tier_plans = tier_plans

        self._unit_anchors: list[UnitHeaderAnchors] = []
        self._all_details: dict[tuple[int, int], tuple[int, tuple[int, ...]]] = {}
        for u_idx, (meta, grid, plan) in enumerate(zip(unit_metas, grids, tier_plans)):
            anc, det_map = extract_anchors_and_details(grid, layout)
            self._unit_anchors.append(
                UnitHeaderAnchors(u_idx, meta[0], meta[1], meta[2], meta[3], tuple(anc))
            )
            for gid, toks in det_map.items():
                self._all_details[(u_idx, gid)] = (plan.group_tiers[gid], tuple(toks))

        self.sent_blocks: set[tuple[int, int]] = set()
        self.acked_blocks: set[tuple[int, int]] = set()
        self.forward_bytes_initial: int = 0
        self.forward_bytes_retransmit: int = 0
        self.retransmit_rounds: int = 0

    def mark_acked(self, pairs: list[tuple[int, int]] | set[tuple[int, int]]) -> None:
        """弱网有损模式下记录已被接收端确认送达的块，确保已确认块绝不重复补发。"""
        for p in pairs:
            self.acked_blocks.add(p)

    def build_anchor_only_packet(self) -> bytes:
        """构建强保护纯锚点骨架首包（不含细节块），供弱网 UDP 分片发送使用。"""
        pkt = TieredVideoPacket(
            task_id=self.task_id,
            pkt_type=PKT_INITIAL_TIER0,
            mode=self.mode,
            temporal_factor=self.temporal_factor,
            round_id=0,
            rows=self.layout.rows,
            cols=self.layout.cols,
            tile_rows=self.layout.tile_rows,
            tile_cols=self.layout.tile_cols,
            unit_anchors=tuple(self._unit_anchors),
            detail_blocks=(),
            question=self.question,
        )
        raw = pack_ev02(pkt)
        self.forward_bytes_initial += len(raw)
        return raw

    def build_detail_chunk_packets(
        self,
        pairs: list[tuple[int, int]],
        round_id: int,
        blocks_per_chunk: int = 4,
        count_as_initial: bool = False,
    ) -> list[tuple[bytes, list[tuple[int, int]]]]:
        """将一组细节块拆分为多个小尺寸 EV02 增量数据报（适配弱网 MTU 与独立块级丢包）。"""
        chunks_out: list[tuple[bytes, list[tuple[int, int]]]] = []
        for i in range(0, len(pairs), max(1, blocks_per_chunk)):
            sub = pairs[i : i + max(1, blocks_per_chunk)]
            blocks = [
                DetailBlockPayload(u, g, self._all_details[(u, g)][0], self._all_details[(u, g)][1])
                for u, g in sub
            ]
            pkt = TieredVideoPacket(
                task_id=self.task_id,
                pkt_type=PKT_DELTA_RETRANSMIT,
                mode=self.mode,
                temporal_factor=self.temporal_factor,
                round_id=round_id,
                rows=self.layout.rows,
                cols=self.layout.cols,
                tile_rows=self.layout.tile_rows,
                tile_cols=self.layout.tile_cols,
                unit_anchors=(),
                detail_blocks=tuple(blocks),
                question="",
            )
            raw = pack_ev02(pkt)
            for p in sub:
                self.sent_blocks.add(p)
            if count_as_initial:
                self.forward_bytes_initial += len(raw)
            else:
                self.forward_bytes_retransmit += len(raw)
            chunks_out.append((raw, list(sub)))
        return chunks_out

    def build_initial_packet(self, max_tier: int = 0) -> bytes:
        """构建首包 EV02（默认只含全部强保护锚点 + Tier-0 高价值块，也可设 max_tier=1 或 2 做预算对比）。"""
        blocks: list[DetailBlockPayload] = []
        for u_idx, plan in enumerate(self.tier_plans):
            gids = list(plan.tier0_groups)
            if max_tier >= 1:
                gids.extend(plan.tier1_groups)
            if max_tier >= 2:
                gids.extend(plan.tier2_groups)
            for gid in sorted(gids):
                tier, toks = self._all_details[(u_idx, gid)]
                blocks.append(DetailBlockPayload(u_idx, gid, tier, toks))
                self.sent_blocks.add((u_idx, gid))

        pkt = TieredVideoPacket(
            task_id=self.task_id,
            pkt_type=PKT_INITIAL_TIER0,
            mode=self.mode,
            temporal_factor=self.temporal_factor,
            round_id=0,
            rows=self.layout.rows,
            cols=self.layout.cols,
            tile_rows=self.layout.tile_rows,
            tile_cols=self.layout.tile_cols,
            unit_anchors=tuple(self._unit_anchors),
            detail_blocks=tuple(blocks),
            question=self.question,
        )
        raw = pack_ev02(pkt)
        self.forward_bytes_initial += len(raw)
        return raw

    def handle_feedback(
        self,
        ef01_bytes: bytes,
        max_delta_bytes: int | None = None,
        allow_resend_unacked: bool = False,
    ) -> RetransmitResult:
        """解析接收端 EF01 反馈，过滤重复与越界请求，并在剩余字节预算内构建增量补传包 EV02。

        - 默认 allow_resend_unacked=False（无损链路模式）：凡 sent_blocks 内已发块均视为重复并跳过。
        - 弱网有损模式 allow_resend_unacked=True：仅 acked_blocks 内已确认送达的块视为重复；
          此前发过但未确认送达的丢包块允许重新补发并记入 recovered_lost_blocks。
        """
        req = unpack_ef01(ef01_bytes)
        if req.task_id != self.task_id:
            raise ValueError(f"反馈包 task_id={req.task_id} 与当前会话 {self.task_id} 不匹配")

        sent_now: list[tuple[int, int]] = []
        recovered_lost: list[tuple[int, int]] = []
        skipped_dup: list[tuple[int, int]] = []
        rejected_inv: list[tuple[int, int]] = []
        deferred: list[tuple[int, int]] = []
        blocks: list[DetailBlockPayload] = []
        seen_in_req: set[tuple[int, int]] = set()

        # 空 delta 包基础封装开销: 20(Header) + 2(block_count) + 2(q_len) + 4(CRC) = 28 B
        est_bytes = EV02_HEADER.size + COUNT_U16.size * 2 + CRC32_STRUCT.size

        for u_idx, g_id in req.missing_blocks:
            pair = (u_idx, g_id)
            if not (0 <= u_idx < self.num_units and 0 <= g_id < self.layout.num_groups):
                rejected_inv.append(pair)
                continue
            already_confirmed = (pair in self.acked_blocks) if allow_resend_unacked else (pair in self.sent_blocks)
            if already_confirmed or pair in seen_in_req:
                skipped_dup.append(pair)
                continue
            seen_in_req.add(pair)

            tier, toks = self._all_details[pair]
            blk_bytes = BLOCK_HEADER.size + len(toks) * 2
            if max_delta_bytes is not None and est_bytes + blk_bytes > max_delta_bytes:
                deferred.append(pair)
                continue

            blocks.append(DetailBlockPayload(u_idx, g_id, tier, toks))
            sent_now.append(pair)
            if allow_resend_unacked and pair in self.sent_blocks:
                recovered_lost.append(pair)
            est_bytes += blk_bytes

        if not blocks:
            return RetransmitResult(None, [], skipped_dup, rejected_inv, deferred, [])

        pkt = TieredVideoPacket(
            task_id=self.task_id,
            pkt_type=PKT_DELTA_RETRANSMIT,
            mode=self.mode,
            temporal_factor=self.temporal_factor,
            round_id=req.round_id,
            rows=self.layout.rows,
            cols=self.layout.cols,
            tile_rows=self.layout.tile_rows,
            tile_cols=self.layout.tile_cols,
            unit_anchors=(),
            detail_blocks=tuple(blocks),
            question="",
        )
        raw = pack_ev02(pkt)
        for pair in sent_now:
            self.sent_blocks.add(pair)
        self.forward_bytes_retransmit += len(raw)
        self.retransmit_rounds += 1
        return RetransmitResult(raw, sent_now, skipped_dup, rejected_inv, deferred, recovered_lost)


@dataclass
class ReceiverSession:
    """接收端弱网重组会话：原地拼合已到达块、追踪覆盖率并按需生成 EF01 反馈包。"""

    task_id: int | None = None
    mode: int | None = None
    layout: TileLayout | None = None
    question: str = ""
    unit_metas: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    anchors: dict[int, list[int]] = field(default_factory=dict)
    received_details: dict[int, dict[int, list[int]]] = field(default_factory=dict)
    received_tiers: dict[tuple[int, int], int] = field(default_factory=dict)
    retransmitted_pairs: set[tuple[int, int]] = field(default_factory=set)
    forward_bytes_received: int = 0
    feedback_bytes_sent: int = 0
    duplicate_blocks_ignored: int = 0

    def apply_packet(self, ev02_bytes: bytes) -> dict[str, int]:
        """校验并原地合并一份 EV02 前向包（首包或增量补传包）。"""
        from .spatial_tiling import build_tile_layout

        pkt = unpack_ev02(ev02_bytes)
        if self.task_id is None:
            if pkt.pkt_type != PKT_INITIAL_TIER0:
                raise ValueError("接收端尚未收到首包 INITIAL_TIER0，无法直接应用补传包")
            self.task_id = pkt.task_id
            self.mode = pkt.mode
            self.layout = build_tile_layout(
                pkt.rows, pkt.cols, tile_rows=pkt.tile_rows, tile_cols=pkt.tile_cols
            )
            self.question = pkt.question
        else:
            if pkt.task_id != self.task_id:
                raise ValueError(f"收到不匹配的 task_id={pkt.task_id}（期望 {self.task_id}）")

        self.forward_bytes_received += len(ev02_bytes)
        for ua in pkt.unit_anchors:
            self.unit_metas[ua.unit_idx] = (
                ua.start_frame_idx,
                ua.end_frame_idx,
                ua.start_ts_ms,
                ua.end_ts_ms,
            )
            self.anchors[ua.unit_idx] = list(ua.anchors)
            self.received_details.setdefault(ua.unit_idx, {})

        added = 0
        for blk in pkt.detail_blocks:
            u_map = self.received_details.setdefault(blk.unit_idx, {})
            if blk.group_id in u_map:
                self.duplicate_blocks_ignored += 1
                continue
            u_map[blk.group_id] = list(blk.tokens)
            self.received_tiers[(blk.unit_idx, blk.group_id)] = blk.tier
            if pkt.pkt_type == PKT_DELTA_RETRANSMIT:
                self.retransmitted_pairs.add((blk.unit_idx, blk.group_id))
            added += 1
        return {"bytes": len(ev02_bytes), "added_blocks": added}

    def build_feedback_for_targets(
        self, target_pairs: list[tuple[int, int]], round_id: int
    ) -> bytes | None:
        """从目标 ROI 块列表中筛出当前确实缺失的块，打包成 EF01；若已全覆盖返回 None 表示终止。"""
        if self.task_id is None or self.layout is None:
            raise RuntimeError("接收端尚未初始化")
        missing: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for u_idx, g_id in target_pairs:
            pair = (u_idx, g_id)
            if pair in seen:
                continue
            seen.add(pair)
            if g_id not in self.received_details.get(u_idx, {}):
                missing.append(pair)
        if not missing:
            return None
        raw = pack_ef01(FeedbackRequest(self.task_id, round_id, tuple(missing)))
        self.feedback_bytes_sent += len(raw)
        return raw

    def coverage_stats(self) -> dict[str, float | int]:
        assert self.layout is not None
        num_units = len(self.anchors)
        total_tokens = num_units * self.layout.total_tokens
        anchor_tokens = num_units * self.layout.num_groups
        detail_tokens = sum(
            len(toks) for u_map in self.received_details.values() for toks in u_map.values()
        )
        received = anchor_tokens + detail_tokens
        return {
            "units": num_units,
            "received_tokens": received,
            "total_tokens": total_tokens,
            "coverage_ratio": round(received / total_tokens, 4) if total_tokens else 0.0,
            "received_detail_blocks": sum(len(m) for m in self.received_details.values()),
            "total_detail_blocks": num_units * self.layout.num_groups,
        }
