# 多模态视频方向（`mod:video`）Emu3 视频 Token 化与弱网补传复现（TOK-6 / TOK-13 预研）

本目录沉淀 `mod:video` 方向的完整可复现实验代码、锁定依赖、协议单元测试与弱网多轮定向补传闭环，供团队在本地单卡环境下快速复跑，并为 `TOK-9`（统一契约评审）、`TOK-13`（视频样包适配）、`TOK-14`（动态选择）与 `TOK-15/16`（接收端推理与按需补传）提供实测依据。

---

## 1. 参考论文与官方实现

- **视觉离散分词底座**：`BAAI/Emu3-VisionTokenizer`（[Hugging Face](https://huggingface.co/BAAI/Emu3-VisionTokenizer) / [ModelScope](https://modelscope.cn/models/BAAI/Emu3-VisionTokenizer)）
  - 架构参数：空间 `8×` 降采样、时间 `4×` 降采样（`temporal_downsample_factor=4`）、离散码本 `codebook_size=32768`、潜向量维度 `embed_dim=4`。
  - 权重完整性：复用 `feat/emu3-image-text` 分支同一组 6 文件 SHA-256 摘要（`model.safetensors` 约 `1,083 MB`），校验通过后全程离线运行（`local_files_only=True`）。
- **核心通信范式参考**：*AdapToC: A Unified Framework for Multi-Task Visual Token Communication*（浙江大学杨照辉、张朝阳团队，[arXiv:2611.28775](https://arxiv.org/abs/2611.28775)），对应「空间分块 + 强保护锚点 + 按价值分级发送 + 部分 Token 恢复 + 按需定向补传」核心思想。

---

## 2. 固定版本与实测环境

- **实测硬件**：Windows / AMD Ryzen 9 9955HX / 15.2 GB RAM / NVIDIA GeForce RTX 5070 Laptop GPU（8 GB VRAM）
- **核心版本**（完整锁文件见 [requirements.lock.txt](requirements.lock.txt)）：
  - `Python 3.12.10`
  - `torch==2.9.1+cu128`（适配 Blackwell `sm_120`）
  - `transformers==4.57.6`、`tokenizers==0.22.2`、`tiktoken==0.14.0`
  - `Pillow==13.0.0`、`opencv-python-headless==5.1.0.95`、`scikit-image==0.26.0`、`numpy==2.5.5`
  - 系统工具：`ffmpeg`（用于严格同口径 H.264 基线编码与对照视频导出）

---

## 3. 最短复跑命令

在仓库根目录配置好 `.venv`（安装 `requirements.lock.txt` 并将校验过的 `Emu3-VisionTokenizer` 放至 `.venv/Emu3-VisionTokenizer/`）后执行：

```powershell
# 0. 运行全部 10 项单元测试（无需加载 GPU 模型，< 0.5 秒）
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s examples/emu3_video_repro -p "test_*.py" -v

# 1. 阶段一：同段视频对比 方式 A（逐帧 2D）vs 方式 B1（独立 4 帧 3D）vs 方式 B2（连续因果 3D）及同口径 H.264
.\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step1_compare_ab --size 256 --sample-fps 12 --max-frames 16
# 也可直接传入任意本地视频：
.\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step1_compare_ab --video <path/to/video.mp4> --size 256 --sample-fps 10 --max-frames 16

# 2. 阶段二：空间分块（48 块）+ 4D 码本嵌入打分 + R1/R3 潜空间恢复 + EV02/EF01 定向 ROI 补传闭环
.\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step2_tiered_retransmit `
    --video <path/to/video.mp4> --mode clip_3d --sample-fps 10 --max-frames 16 `
    --roi-unit 2 --roi-box "0.30,0.12,0.78,0.82" --question "画面中电脑前的同学在做什么？"

# 3. 阶段三：本机双端口 UDP + 固定种子弱网丢包模拟（15% 丢包 / 50 kbps / 80 ms）+ L1/L2 多轮自动补传闭环
# L1（零大模型，纯靠锚点 4D 潜空间梯度自动选块）
.\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step3_closed_loop_udp `
    --video <path/to/video.mp4> --mode clip_3d --sample-fps 10 --max-frames 16 `
    --advisor uncertainty --target-unit 2 --loss-rate 0.15 --bandwidth-kbps 50 --delay-ms 80

# L2（Set-of-Mark 0..47 网格编号标尺 + 可插拔 VLM 回调，默认使用离线模拟回调，也可切换 --advisor openai_vlm）
.\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step3_closed_loop_udp `
    --video <path/to/video.mp4> --mode frame_2d --sample-fps 1.5 --max-frames 16 `
    --advisor mock_vlm --target-unit 10 --roi-box "0.42,0.15,0.66,0.72" --loss-rate 0.15 --bandwidth-kbps 50

# L2 步进式外部真实 VLM / 子代理 / 人工交互会话（完全隔离原图，逐轮输入 JSON 决策驱动真实 UDP 补传）
.\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step3_vlm_session init `
    --video <path/to/video.mp4> --mode clip_3d --sample-fps 10 --max-frames 16 --target-unit 2 `
    --question "画面中坐在电脑前的同学正在做什么？穿着什么颜色的衣服？" --out examples/emu3_video_repro/outputs/vlm_session
.\.venv\Scripts\python.exe -X utf8 -m examples.emu3_video_repro.step3_vlm_session step `
    --session-dir examples/emu3_video_repro/outputs/vlm_session --decision-file decision_r1.json
```

---

## 4. 核心实测数据汇总（RTX 5070 Laptop 8 GB）

### 4.1 阶段一：真实实验室竖屏视频（`720×1280` HEVC → `144×256`，网格 `32×18 = 576` Token/单元）

| 抽帧场景 | 方案 | 单元数 | EV01 总字节 | 有效码率 | 相对同口径 H.264 | 编 / 解耗时 | 峰值显存 | PSNR / SSIM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10 fps 连续画面**（16 帧 = 1.60 s） | 同口径 H.264 (`CRF=23`) | — | `19,244 B` | `96.18 kbps` | 基线 | — | — | 基线 |
| 10 fps 连续画面 | 方式 A：逐帧 2D | 16 帧 | `18,801 B` | `93.96 kbps` | -2.3% | `2236 / 5508 ms` | `2,487 MB` | `24.39 dB / 0.8024` |
| **10 fps 连续画面** | **方式 B1：独立 4 帧 3D** | **4 切片** | **`4,761 B`** | **`23.79 kbps`** | **-75.3%** | **`573 / 1376 ms`** | **`2,489 MB`** | **`23.53 dB / 0.7774`** |
| 10 fps 连续画面 | 方式 B2：连续因果 3D | 4 切片 | `4,761 B` | `23.79 kbps` | — | `814 / 12133 ms` | `8,861 MB` | `12.57 dB / 0.4293`（崩溃） |
| **1.5 fps 全程巡检**（16 帧 = 10.67 s） | 同口径 H.264 (`CRF=23`) | — | `99,474 B` | `74.57 kbps` | 基线 | — | — | 基线 |
| **1.5 fps 全程巡检** | **方式 A：逐帧 2D** | **16 帧** | **`18,801 B`** | **`14.09 kbps`** | **-81.1%** | **`2337 / 5498 ms`** | **`2,487 MB`** | **`24.51 dB / 0.8253`** |
| 1.5 fps 全程巡检 | 方式 B1：独立 4 帧 3D | 4 切片 | `4,761 B` | `3.57 kbps` | -95.2% | `577 / 1386 ms` | `2,489 MB` | `18.93 dB / 0.5642`（大位移重影） |

> 同口径说明：所有 H.264 基线均使用与 Emu3 输入**完全相同的缩放后抽样帧序列**以 `libx264 -crf 23` 编码，不包含原 720p/30fps 冗余分辨率差异。

### 4.2 阶段二：48 块分层与定向 ROI 补传（真实实验室视频）

| 场景 | 阶段 | 覆盖率 | 前向 (B) | 反馈 (B) | 总码率 | 相对 H.264 | 全图 PSNR/SSIM | ROI PSNR/SSIM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10 fps + B1**（目标：人物与屏幕） | `Tier-0` 首包 (R1 锚点) | 29.3% | `1,802` | `0` | `9.01 kbps` | -90.6% | `11.46 / 0.3173` | `11.26 / 0.1812` |
| 10 fps + B1 | `Tier-0` 首包 (R3 潜插) | 29.3% | `1,802` | `0` | `9.01 kbps` | -90.6% | `13.86 / 0.3704` | `15.62 / 0.2718` |
| **10 fps + B1** | **`Tier-0` + ROI 补传 (R3)** | **37.0%** | **`2,294`** | **`79`** | **`11.86 kbps`** | **-87.7%** | `14.38 / 0.4208` | **`20.82 / 0.5977`** |
| 10 fps + B1 | 盲发 60% (`Tier-0+1`) | 59.9% | `3,658` | `0` | `18.28 kbps` | -81.0% | `17.54 / 0.5615` | `18.58 / 0.4122` |
| 10 fps + B1 | 全量 100% | 100.0% | `6,094` | `0` | `30.46 kbps` | -68.3% | `23.53 / 0.7774` | `22.30 / 0.6478` |
| **1.5 fps + A**（目标：桌上机器人） | `Tier-0` 首包 (R3 潜插) | 29.3% | `6,992` | `0` | `5.24 kbps` | -93.0% | `14.12 / 0.4300` | `14.84 / 0.3765` |
| **1.5 fps + A** | **`Tier-0` + ROI 补传 (R3)** | **30.1%** | **`7,194`** | **`39`** | **`5.42 kbps`** | **-92.7%** | `14.15 / 0.4335` | **`19.75 / 0.6821`** |
| 1.5 fps + A | 盲发 60% (`Tier-0+1`) | 59.9% | `14,416` | `0` | `10.81 kbps` | -85.5% | `17.65 / 0.6120` | `16.46 / 0.5418` |
| 1.5 fps + A | 全量 100% | 100.0% | `24,160` | `0` | `18.11 kbps` | -75.7% | `24.51 / 0.8253` | `20.97 / 0.7293` |

### 4.3 阶段三：15% 丢包 / 50 kbps / 80 ms 单向时延 · 本机双端口 UDP 多轮闭环

| 实验组 | 决策器 | UDP 发包 / 丢包 | 前向 + 反馈总字节 | 相对 H.264 | 终止原因 | 目标单元画质演进 (全图 / ROI PSNR) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| 10 fps + B1 | **L1 锚点不确定性**（零大模型） | `18 / 4` | `2,974 + 141 = 3,115 B` | **-83.8%** | `max_rounds_reached` (3 轮) | `14.31/14.56` → **`16.84 / 17.54 dB`** |
| **10 fps + B1** | **L2 Set-of-Mark VLM**（同字节！） | `18 / 4` | `2,974 + 141 = 3,115 B` | **-83.8%** | **`vlm_confident_stop`** (4 轮) | `14.31/14.56` → **`16.73 / 20.82 dB`** |
| **1.5 fps + A** | **L2 Set-of-Mark 模拟 VLM** | `49 / 10` | `8,742 + 116 = 8,858 B` | **-91.1%** | **`vlm_confident_stop`** (5 轮) | `13.20/13.68` → **`14.13 / 19.76 dB`** |
| **10 fps + B1** | **L2 真实盲测多模态子代理**（无 `--roi-box`） | `16 / 4` | **`2,725 + 94 = 2,819 B`** | **-85.4%** | **`vlm_confident_stop`** (2 轮补传) | 全视频仅传 29.3% Token，准确识别低头看手机 + 深色卫衣黑裤 |
| **1.5 fps + A** | **L2 真实盲测多模态子代理**（无 `--roi-box`） | `51 / 10` | **`8,974 + 117 = 9,091 B`** | **-90.9%** | **`vlm_confident_stop`** (3 轮补传) | 连续 2 轮丢包自动追补，准确描述中心黑黄机械臂支架与黑色设备 |

> 所有实验均通过 `max_pixel_diff == 0`（100% 覆盖时 R3 与原生 `model.decode()` 逐像素一致）、`duplicate_blocks_ignored_at_rx == 0`（已确认块零重发）以及异常反馈（重复/越界 `unit_idx` 与 `group_id`）拦截验收。

---

## 5. 关键工程发现与已知限制（供全组避坑）

1. **严禁直接将 `T > 4` 整段送入 Emu3 时间维（方式 B2 崩溃铁律）**：`Emu3-VisionTokenizer` 的因果 3D 卷积和 `BatchNorm3d` 仅在 `T = 4` 单切片上训练。传入 `T = 16` 会导致第 2 切片起激活爆炸（PSNR 跌至 `11–15 dB`、画面泛白）且峰值显存从 `2.49 GB` 暴涨至 `8.86 GB`。工程实现必须按 4 帧切块独立编码（方式 B1）。
2. **方式 A 与方式 B1 必须按场景切换**：低帧率大幅度转镜（1～2 fps）应选方式 A（比 H.264 省 81%，清晰不糊）；高帧率连续流（8～15 fps）应选方式 B1（比 H.264 省 75%、编码 `36 ms/帧`、画质近乎持平方式 A）。
3. **离散码本 ID 严格相等率 < 2%，不可直接做 ID 级帧间去重**：32,768 码本词条密集且存在镜头滑动，必须将 Token 映回 `4` 维码本嵌入向量空间（`model.quantize.embedding.weight`）衡量空间复杂度与时间变化量。
4. **原生支持横屏/竖屏网格**：真实手机/机器狗视频可能是 `32×18` 竖屏或 `18×32` 横屏，所有分块与补传坐标均应基于动态 `(rows, cols, tile_rows, tile_cols)` 而非写死横屏尺寸。
5. **Tokenizer 不含问答推理，且零训练 R3 首轮画质有限**：`Emu3-VisionTokenizer` 仅做编解码；零训练 R3 潜空间插值能把 30% 首包比 R1 提升 `+3.0 ~ +4.4 dB` 以供定位，但细节清晰度仍依赖后续定向补传（或接收端接专用恢复网络）。后续接入真实多模态大模型问答请通过 `feedback_policy.py` 中的 `FeedbackAdvisor` / `SetOfMarkVLMAdvisor` 对接 `TOK-15`。

---

## 6. 目录文件索引

| 文件 | 用途 |
| :--- | :--- |
| `video_codec.py` | `Emu3-VisionTokenizer` 离线 SHA-256 校验与方式 A / B1 / B2 编解码 |
| `video_packet.py` | 阶段一 `EV01` 基础视频二进制包与字节账本 |
| `spatial_tiling.py` | 通用横/竖屏空间分块、强保护锚点与 4D 码本嵌入空间打分 |
| `latent_restore.py` | 接收端 R1 锚点填补与 R3 4D 潜空间 k-NN 高斯插值补全 |
| `tiered_packet.py` | 阶段二/三 `EV02` 分级前向包、`EF01` 反馈包与收发状态机 |
| `feedback_policy.py` | `FeedbackAdvisor` 统一接口、L1 锚点不确定性决策器与 L2 Set-of-Mark VLM 适配器 |
| `generate_sample_video.py` | 可公开复现的巡检测试短片生成器 |
| `step1_compare_ab.py` | 阶段一方式 A / B1 / B2 与同口径 H.264 对比入口 |
| `step2_tiered_retransmit.py` | 阶段二分级保护、R1/R3 对比与定向 ROI 补传闭环入口 |
| `step3_closed_loop_udp.py` | 阶段三本机双端口弱网 UDP 多轮补传闭环入口（L1 / 模拟 L2 / OpenAI 兼容 API） |
| `step3_vlm_session.py` | 阶段三步进式外部真实 VLM / 子代理盲测会话驱动（`init` + `step`，完全隔离原图） |
| `test_*.py` | 10 项离线单元测试（协议、分块、打分、潜空间插值、UDP 丢包恢复与闭环终止） |
| `VIDEO_CONTRACT_PROPOSAL.md` | 面向 `TOK-9` 统一契约评审的视频侧字段提案与 `TOK-13/15/16` 接口映射 |
