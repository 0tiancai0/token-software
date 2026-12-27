# 视频侧对 `TOK-9` 统一 Token 契约的字段提案与接口映射

> **提案状态**：待 `TOK-9` 双端评审（对应 `docs/contracts/token_schema.md`）  
> **关联工单**：`TOK-9`（共享契约）、`TOK-13`（`mod:video` 视频样包）、`TOK-14`（动态选择）、`TOK-15`（部分 Token 推理）、`TOK-16`（定向补传闭环）  
> **已验证参考实现**：`examples/emu3_video_repro/`（`EV02` 前向分级包 + `EF01` 反向补传反馈包 + `FeedbackAdvisor`）

---

## 一、逐项回应 `docs/contracts/token_schema.md` 的五个核心问题

| 契约问题 | 视频侧实测验证的提案设计 | 对应实现与验证证据 |
| :--- | :--- | :--- |
| **1. 一次任务怎样对应到包、组和 Token？** | 四级唯一坐标：`(task_id, unit_idx, group_id, round_id)`。<br>- `task_id` (`uint32`) 贯穿一次完整问答任务的所有前向包与反馈包；<br>- `unit_idx` (`uint16`) 定位时间单元（方式 A 为第 `u` 帧，方式 B1 为第 `u` 个 4 帧切片），并显式绑定原始 `[start_frame_idx, end_frame_idx]` 与 `[start_ts_ms, end_ts_ms]`；<br>- `group_id` (`uint16`) 定位单元内第 `g` 个空间块（例如 `8×6 = 48` 块，每块 `1` 个强保护锚点 + `11` 个细节 Token）；<br>- `round_id` (`uint8`) 区分首包（`0`）与第 `k` 轮定向补传（`1..N`）。 | `tiered_packet.py` 中的 `EV02_HEADER`（20 B）、`UNIT_ANCHOR_META`（18 B/单元）与 `BLOCK_HEADER`（7 B/块）；`test_step2_tiered.py` 通过编解码与回溯测试。 |
| **2. 接收端如何解释部分 Token？** | 轻量描述符必须包含 6 个必填字段：`modality="video"`、`codec_version`（如 `emu3-vq-v1` + 权重 SHA-256 摘要）、`mode`（`1=frame_2d` / `2=clip_3d_indep`）、`temporal_factor`（`1` 或 `4`）、视觉网格 `(rows, cols)`（**禁止写死横屏**，实测真实竖屏为 `32×18`）、以及空间分块拓扑 `(tile_rows, tile_cols)`。每个视觉 Token 固定为大端 `uint16`（码本范围 `0..32767`，单位：2 字节/Token）。 | `spatial_tiling.py` 已验证横屏 `18×32`、竖屏 `32×18`、方图 `24×24` 及非整除 `25×19`；接收端收到首包锚点后即可用 R3 潜空间插值直接解码重建。 |
| **3. 筛选结果如何交给发送适配层？** | 统一按块级三档优先级 `tier ∈ {0, 1, 2}` 表达：<br>- **强保护锚点**固定归属 `Tier-0` 首包（48 个锚点仅占 `8.3%` Token = `96 B/单元`），走强纠错/可靠传输；<br>- **细节块 `(unit_idx, group_id)`** 由 `TOK-14` 选择器（当前原型在 4D 码本嵌入空间按空间复杂度 + 跨单元变化打分）赋权并划分 `Tier-0 / Tier-1 / Tier-2`，发送适配层拆成小于无线 MTU（建议 `≤ 1200 B`，每包约 4 块）的独立增量数据报按 `Tier` 顺序发送。 | `spatial_tiling.py` 的 `score_and_tier_units()` 预留 `roi_boost` 外部任务权重接口；`step2_tiered_retransmit.py` 已验证 30% 与 60% 两档链路预算输出与记录。 |
| **4. 接收端怎样精确请求补传？** | 极简二进制反馈包 **`EF01`**（总长 `15 + 4×K` 字节，请求 8 块仅 `47 B`）：`magic("EF01") | task_id | round_id | num_reqs | [(unit_idx, group_id)...] | CRC32`。<br>- **重复请求处理**：发送端维护已确认送达集合 `acked_blocks`（无损模式等同 `sent_blocks`），重复请求已确认块直接跳过记入 `skipped_duplicate`，严禁重发；在有损 UDP 模式下，已发送但未 `ack` 的丢包块允许重新补发并记入 `recovered_lost_blocks`；<br>- **未知/越界标识处理**：越界的 `unit_idx` 或 `group_id` 显式拦截记入 `rejected_invalid`，不崩溃、不发脏包；`task_id` 不匹配直接抛出协议错误。 | `tiered_packet.py` + `test_step2_tiered.py` + `test_step3_closed_loop.py` 均验证了正常补传、丢包恢复、重复过滤与越界拦截。 |
| **5. 如何对齐结果与通信开销？** | 严格分项计量，**全部以应用层实际传输字节数（Bytes）和换算码率（kbps）报告**，并单独标注是否包含反向反馈：<br>1. `forward_bytes_initial`（首包强保护锚点 + Tier-0 分片）；<br>2. `forward_bytes_retransmit`（各轮补传与丢包恢复前向字节）；<br>3. `feedback_bytes_total`（各轮 `EF01` 反向字节）；<br>4. `simulated_network_ms` 与 `wall_clock_ms`（分离模拟无线传输耗时与本机 GPU 编解码耗时）；<br>5. 对比传统媒体必须使用**同抽样帧、同分辨率、同帧率编码的 H.264** 作为公平基线。 | `step3_closed_loop_udp.py` 输出的 `results_step3.json` 完整记录每一笔 UDP 数据报收发、丢弃与分项字节账本。 |

---

## 二、正反例校验清单（供 `TOK-9` 双端复核）

- **有效正例 1（`EV02 INITIAL_TIER0`）**：`task_id=201`, `mode=2 (clip_3d_indep)`, `temporal_factor=4`, `rows=32, cols=18`, `tile_rows=8, tile_cols=6`, 4 个切片各带 48 个锚点 + 11 个 Tier-0 细节块（29.3% Token 覆盖），总计 `1,802 B`，接收端 `unpack_ev02()` 与 `ReceiverSession.apply_packet()` 无损还原。
- **有效正例 2（`EF01` → `EV02 DELTA_RETRANSMIT`）**：接收端发出 16 个缺失块请求 `EF01`（`79 B`）→ 发送端仅返回缺失块的 `EV02 DELTA`（`492 B`，不含重复锚点与问题文本）→ 接收端原地拼回，ROI PSNR 由 `15.62 dB` 升至 `20.82 dB`。
- **无效反例（均已写入单元测试断言拒绝）**：
  1. CRC32 尾字节任意翻转 → `ValueError`；
  2. `mode=1 (frame_2d)` 但 `temporal_factor=4`（或反之）→ `ValueError`；
  3. 视觉码本 ID `>= 32768` 或 `< 0` → `ValueError`；
  4. 同一 `EV02` 包内出现重复 `(unit_idx, group_id)` → `ValueError`；
  5. `EF01` 中携带 `task_id` 不匹配 → `ValueError`；携带越界 `group_id=99` 或已确认块 → 零字节补发，分别归入 `rejected_invalid` 与 `skipped_duplicate`。

---

## 三、待 `TOK-9` 定版后到 `TOK-13 / 14 / 15 / 16` 的平滑迁移路径

1. **视频模块迁入 `TOK-13`（`src/client/tokenization/video/`）**：`TOK-9` 定版公共 schema（放 `src/common/schemas/`）后，直接把 `video_codec.py` + `spatial_tiling.py` 封装为统一的 `VideoTokenizer`，输入短视频路径 + `mode (frame_2d | clip_3d_indep)`，输出标准契约包及时间戳/分块索引。
2. **对接 `TOK-14` 动态筛选（`src/client/selection/`）**：`spatial_tiling.score_and_tier_units()` 已提供 `roi_boost` 钩子；施俊宇的选择器可直接复用 4D 码本嵌入空间得分，再叠加文本-视觉相关性权重按链路预算输出待发 `(unit_idx, group_id)` 列表。
3. **对接 `TOK-15 / 16` 接收端推理与补传（`src/server/reassembly/`、`inference/`、`feedback/`）**：
   - `latent_restore.py` 的 R3 潜空间插值可直接作为 `src/server/reassembly/` 的视频零训练恢复器；
   - `feedback_policy.py` 的 `FeedbackAdvisor` + `render_set_of_mark_grid()` 已把 `0..47` 网格标注图与结构化 JSON 提问协议准备好，接收端只需把 `MockSetOfMarkVLM` 替换为实际的多模态推理模型（如 `Qwen-VL` / `Emu3-Chat` / 服务器 API）即可跑通完整视觉问答闭环。
