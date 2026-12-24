# 多模态文本方向（`mod:text`）LLMLingua-2 本地最小复现示例（TOK-6）

本目录沉淀 `TOK-6` 文本方向的最小开源复现代码、锁定依赖、测试样本与弱网分层原型，供团队成员在本地单卡环境下快速复跑验证。

---

## 1. 论文与官方实现

- **论文名称**：*LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression*（ACL 2024, [arXiv:2403.12968](https://arxiv.org/abs/2403.12968)）
- **官方实现**：[microsoft/LLMLingua](https://github.com/microsoft/LLMLingua)（对照源码固定 Commit：`2c6af3f84b9a8f85d6b0903ec13dbed26b7dccf8`）
- **实测模型权重**：
  - 轻量版：`microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`（~110M，峰值显存 ~703 MB）
  - 标准版：`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`（~355M，FP32 ~2166 MB / FP16 ~1.1 GB）

## 2. 固定版本与本机环境

- **实测硬件**：Windows / Intel Core Ultra 7 255HX / 16 GB RAM / NVIDIA RTX 5060 Laptop GPU（8 GB VRAM）
- **核心版本**（完整锁文件见 [requirements.lock.txt](requirements.lock.txt)）：
  - `Python 3.12.12`
  - `torch==2.9.1+cu128`（适配 Blackwell `sm_120`）
  - `llmlingua==0.2.2`
  - `transformers==5.27.1`

## 3. 最短复跑命令

在 `examples/llmlingua2_repro/` 目录下准备 Python 3.12 虚拟环境并安装依赖后，直接运行：

```powershell
# Step 1：最小中文复现 + 逐 Token 保留概率 P(keep) 解剖
python step1_minimal_repro.py --model mbert --rate 0.5

# Step 2：双模型（mBERT vs XLM-R-large）在 10 条具身测试集上 4 档压缩率对比评测
python step2_benchmark_eval.py --models mbert xlmr

# Step 2 交互测试台：自由测试任意英文/中文句子（支持交互模式）
python step2_try_yourself.py --models xlmr --preset en1
python step2_try_yourself.py --models xlmr --interactive

# Step 3：弱网分层打包（Tier-0/1/2）+ 结构/否定词保护 + 超短直通 + 原位补传原型
python step3_weaknet_tiered_proto.py --case all
```

> 注：首次运行会自动从 Hugging Face 拉取权重并缓存在当前目录 `.cache/hf`（可通过环境变量 `HF_HOME` 自定义缓存路径；如直连较慢可配置 `HF_ENDPOINT=https://hf-mirror.com`）。

## 4. 样例输入/输出与核心实测数据

### 4.1 中文 10 条双机器狗指令 4 档压缩对比（RTX 5060）

| 模型 | 峰值显存 | `rate` | 去空格净字节占比 | 平均单条耗时 | 关键信息保留率（53 要点） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mBERT` (110M) | 702.9 MB | `0.7` | 64.9% | 21.65 ms | 44/53 (83.0%) |
| `mBERT` (110M) | 702.9 MB | `0.5` | 46.1% | 21.58 ms | 35/53 (66.0%) |
| `mBERT` (110M) | 702.9 MB | `0.3` | 27.7% | 21.56 ms | 22/53 (41.5%) |
| `XLM-R-large` (355M) | 2165.5 MB | `0.5` | 35.6% | 60.94 ms | 22/53 (41.5%) |

### 4.2 原生英文指令压缩样例（`XLM-R-large`, `rate=0.5`, 54.7 ms）

- **输入（237 B）**：
  `Robot Dog 1 found a red first-aid kit near the second door on the east corridor. The door is half open and the floor ahead is flooded so you must detour. Please ask Robot Dog 2 to bring a spare battery and support from the north passage.`
- **输出（121 B，体积降为 51.1%）**：
  `Dog 1 red first-aid kit second door east corridor. half open floor flooded detour. ask Dog 2 spare battery north passage.`

### 4.3 Step 3 弱网分层打包与原位补传原型（`XLM-R-large` FP16，稳态 ~8.3–9.7 ms）

- **告警指令（原文 188 B）**：
  - 极弱网首包仅发 `Tier-0`（纯文本 99 B，52.7%）：`WARNING ground collapsed Robot Dog 1 DO NOT move retreat 3 meters ask 2 spare battery north passage`（否定词 `DO NOT` 与关键数字 100% 保留）
  - 接收端按需补传 `Tier-1` 并按 `orig_pos` 原地拼回（零重复，累计纯文本 142 B）：`WARNING: ground ahead collapsed! Robot Dog 1, DO NOT move forward retreat 3 meters rear-left ask Robot Dog 2 bring spare battery north passage`
- **超短指令（`STOP IMMEDIATELY!`，17 B）**：自动触发超短句直通保护（Bypass），100% 进 `Tier-0` 不压缩。

## 5. 已知限制与后续接口建议

1. **原版 `XLM-R-large` 中文整段误删问题**：官方 `__merge_token_to_word` 依赖英文空格标记 `▁` 切词，无空格中文会被按逗号合并成“超大词”，导致整段丢失或超短句（如 `立即停止！`）被删空；**英文原生协议适应性远优于中文直推**，若需支持中文则需绕过官方合并函数并引入 `jieba` 词级聚合。
2. **原版任务无关，存在否定词丢失风险**：告警句中 `不`、`不要` 等否定词得分低于动词，需通过安全词白名单/任务重加权硬保护防语义反转。
3. **并列序号与结构符号易损坏**：原版扁平建模易出现半残 `(iii` 或丢失冒号 `:` 导致标题与正文混杂；Step 3 原型已验证通过结构原子化 + 极简分隔符（`|1`、`:`）解决。
4. **固定 `rate` 与 JSON 协议头膨胀**：建议后续在 `TOK-14`/`TOK-16` 引入动态自适应阈值/预算控制，并在实际传输层采用二进制紧凑编码（如 `uint8 orig_pos + uint16 token_id`）替代明文 JSON 数组。
