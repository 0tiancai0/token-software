# Token 通信项目软件端

本仓库用于存放 Token 通信项目的软件端实现。项目目标是在弱网环境下，将文本、图像和视频等任务相关信息转换为 Token，并通过通信链路传输，支持接收端完成相应推理或任务处理。

## 计划范围

- 端侧采集、预处理和多模态 Token 化
- 面向任务的 Token 选择与传输策略
- 通信接口适配和接收端处理
- 端到端联调、测试和演示

## 软件架构

```text
src/
├── client/                 发送端软件
│   ├── capture/            数据采集
│   ├── preprocessing/      输入预处理
│   ├── tokenization/       多模态 Token 化
│   ├── selection/          任务相关 Token 选择
│   └── transport/          发送端通信适配
├── server/                 接收端软件
│   ├── transport/          接收端通信适配
│   ├── reassembly/         Token 组织与重组
│   ├── inference/          接收端推理接口
│   └── feedback/           结果反馈与补传请求
└── common/                 两端共享定义
    ├── protocol/           通信协议定义
    └── schemas/            数据结构定义
docs/                       设计与使用文档
tests/
├── unit/                   模块测试
└── integration/            端到端测试
examples/                   示例入口
```

模块关系和数据流见 [软件架构说明](docs/architecture.md)。
团队职责和推进节奏见 [项目分工](docs/project-division.md)。

## Emu3 图片和文本实验

一条命令可以处理图片、文本或图文组合。发送端将图片变成二维视觉码本索引，将文字变成普通文本 ID。接收端仅靠数据包和相同版本的分词器就能还原文字并有损重建图片。程序不执行图片问答。

### 首次准备

在仓库根目录用 PowerShell 运行。需要 Python 3.11 或更高版本，已在 Windows、Python 3.14 和 CPU 验证。已有虚拟环境可跳过第一行。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-emu3.txt
.venv\Scripts\python.exe -X utf8 -m examples.setup_emu3
```

默认从 ModelScope 的 BAAI 仓库下载 [视觉分词器](https://huggingface.co/BAAI/Emu3-VisionTokenizer) 和 [文本词表](https://huggingface.co/BAAI/Emu3-Chat) 到本地 .venv。可加 `--source huggingface`。视觉权重约 1.08 GB。加载前会校验 SHA-256，再离线运行对应的官方 Python 代码。只用文本时可仅安装 tiktoken 并执行 `examples.setup_emu3 --text-only`，具体命令见下方文本实验。

### 运行与复核

把图片路径替换成本地 JPG 或 PNG。纯文本不需要加载视觉模型。首次启动视觉模型可能需要等待。

```powershell
$py = ".venv\Scripts\python.exe"
$img = "C:\Windows\Web\Screen\img100.jpg"
& $py -X utf8 -m examples.emu3_demo --image $img --out outputs/image
& $py -X utf8 -m examples.emu3_demo --text "机器人发现目标" --out outputs/text
& $py -X utf8 -m examples.emu3_demo --image $img --text "机器人发现目标" --task-id 10 --udp --out outputs/demo
& $py -X utf8 -m examples.emu3_demo --read outputs/demo/packet.bin --out outputs/receiver
& $py -X utf8 -m unittest discover -s tests/unit
```

- `packet.bin` 是实际应用层传输内容。可选的 `--udp` 只做本机回环，单个数据报最多 65,507 字节。默认直接在内存中打包和解包。
- `tokens.json` 记录任务编号、两组完整 ID、各组载荷字节、总包长度和解码文本。含图时会得到 `reconstructed.png`。这些输出仅供本地查看，不随包传输。重复实验请用不同的 `--out` 目录。
- 图片按比例缩放并将各边对齐到 8 的倍数，长边默认 256，可用 `--size` 指定 64 到 512 之间的 8 的倍数。网格行数和列数分别为处理后高度和宽度的 1/8。缩放和量化都会损失细节。使用 `--device cpu` 可强制选择 CPU。

### 图文实验包 ET01

此格式供 TOK-10 和 TOK-11 联调参考，待 TOK-9 评审。旧版文本收发命令仍然独立可用。新入口拒绝空白指令，可省略文本仅传图。普通文本采用 NFC 规范化，控制标记按字面编码。视觉 ID 取值 0 到 32767，属于独立码本，不能直接当作 Emu3-Chat 的输入 ID。

| 顺序 | 内容 | 字节数 |
| --- | --- | ---: |
| 1 | ASCII 标记 ET01、任务 ID、网格行数和列数 | 4 + 4 + 2 + 2 |
| 2 | 逐行视觉 ID，纯文本时网格为 0 × 0 | 2 × 视觉词元数 |
| 3 | 文本 v3 帧，纯图片时为零长度载荷 | 3 + 3 × 文本词元数 |
| 4 | 前述内容的 CRC32 | 4 |

多字节数值使用大端。实测 256 × 144 的图片生成 576 个视觉词元，文本「机器人发现目标」生成 3 个词元。应用层共 19 + 1152 + 9 = 1180 字节，不含 IP 和 UDP 头。此数字不能直接用于和原分辨率 JPEG 比较压缩率。

## 文本指令收发实验

### 自动选择编码

完成下方 Qwen 环境配置后，可在仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m examples.text_demo --adaptive "A区 12:30 🌧" "机器人发现目标" "Please check camera 2."
```

发送端调用 `pack_adaptive(text, tokenizer)`，按整条消息比较两种载荷。版本 1 用短语词表替换常用词，其他部分保留 UTF-8。仅当版本 2 的 Qwen ID 序列更短且能逐字符还原时，才选用版本 2。接收端用 `unpack_adaptive(packet, tokenizer)` 读取版本号并还原文本。两端都需要支持这两种版本。

例如 `A区 12:30 🌧` 的 UTF-8 原文为 15 字节，固定使用 Qwen 时载荷为 33 字节，自动模式选择 15 字节的 UTF-8 载荷。加上相同的 3 字节消息头，两种方案分别发送 36 和 18 字节。自动模式的目标是减少字节数，发送端仍需进行分词。接收端若需要模型 ID，可对还原的文本重新分词。

### Emu3-Chat 文本词元（版本 3）

在仓库根目录使用已有虚拟环境。首次配置运行以下两行。

```powershell
.venv\Scripts\python.exe -m pip install tiktoken==0.14.0
curl.exe -fL -o .venv/emu3.tiktoken https://modelscope.cn/models/BAAI/Emu3-Chat/resolve/master/emu3.tiktoken
```

运行本机 UDP 收发与单元测试。

```powershell
.venv\Scripts\python.exe -X utf8 -m examples.text_demo --emu3 "机器人发现目标" "A区 12:30 🌧"
.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests/unit -p test_emu3_tokens.py
```

[编解码模块](src/common/protocol/emu3_tokens.py) 使用 [BAAI/Emu3-Chat](https://huggingface.co/BAAI/Emu3-Chat) 的普通文本词表、切分规则和 NFC 规范化。收发两端启动时各调用一次 `load_tokenizer()` 校验词表。发送端依次调用 `encode`、`pack_ids`，接收端依次调用 `unpack_ids`、`decode`。模型控制标记按字面文本编码，不添加对话模板，不加载推理权重。组合字符可能因 NFC 发生变化。

版本 3 使用 1 字节版本号、2 字节载荷长度，每个普通文本 ID 占 3 字节，数值按大端写入。消息总长度为 3 + 3 × 词元数，不含 IP/UDP 头。空文本只产生消息头。数字和符号密集时，消息可能比原文更长。此模式独立于 `--adaptive`。

#### 官方 Emu3 分词器与三方对照

先按上面版本 3 和下面版本 2 的步骤下载两个普通词表。首次配置官方分词器时，在仓库根目录运行以下 PowerShell 命令。

```powershell
.venv\Scripts\python.exe -m pip install transformers==4.57.6 tokenizers==0.22.2
$dir = ".venv/Emu3-Chat"
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item .venv/emu3.tiktoken $dir
foreach ($name in "tokenization_emu3.py","emu3_vision_tokens.txt","special_tokens_map.json","tokenizer_config.json") {
    curl.exe -fL "https://modelscope.cn/models/BAAI/Emu3-Chat/resolve/master/$name" -o "$dir/$name"
    if ($LASTEXITCODE -ne 0) { throw "下载失败 $name" }
}
```

[官方入口](src/common/protocol/emu3_official.py) 校验五个文件的 SHA-256，再用 `AutoTokenizer` 在本地加载 BAAI 的自定义 Python 代码。只使用分词器，未安装 PyTorch 的提示不影响验证。下载内容若有变化，应复核来源和代码再更新摘要。

```powershell
# 用官方分词器做本机 UDP 收发
.venv\Scripts\python.exe -X utf8 -m examples.text_demo --emu3-official "机器人发现目标"
# 离线对比官方 Emu3、轻量 Emu3 和 Qwen3-VL，可追加自己的文本
.venv\Scripts\python.exe -X utf8 -m examples.compare_tokenizers "Robot A 到达 2 号点"
```

[对照脚本](examples/compare_tokenizers.py) 将 Qwen 的 ByteLevel 表示转回字节，逐项比较 151,643 个普通 ID，并验证 15 条样例的编码、解码和 Emu3 版本 3 打包。三方普通词表一致，预切分表达式相同，均进行 NFC 规范化。样例通过不能保证任意输入均一致。

官方 Emu3 将 ID `151646` 解释为 `<|extra_0|>`，Qwen3-VL 则解释为 `<|object_ref_start|>`。即使设置 `add_special_tokens=False`，原文中已有的特殊标记仍可能被识别。版本 3 只接受 0 到 151642，官方模式会拒绝发送超出范围的标记。要传输标记的字面文本，用 `--emu3`。

### Qwen 文本词元（版本 2）

在仓库根目录运行。已配置好本机环境时，只需执行以下命令。第二条可以换成自己的指令。


语言、依赖、接口细节和运行步骤将在实现方案确定后补充。

第一次认领开发任务时，请按[成员协作指南](docs/collaboration.md)从 Linear 的 `TOK` 团队建立分支、提交 PR 并交接验证结果。使用编程助手时请先读[仓库工作约定](AGENTS.md)。共享接口的讨论和评审记录放在 [Token 契约草案](docs/contracts/token_schema.md)。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m examples.text_demo --qwen
.\.venv\Scripts\python.exe -X utf8 -m examples.text_demo --qwen "机器人发现目标"
```

首次在另一台 Windows 电脑上搭建时，先执行以下命令。本机测试使用 Python 3.14，只下载 Qwen3-VL-2B-Instruct 的文本分词器，之后可以离线运行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install tokenizers==0.22.2
curl.exe -fL -o .venv/qwen3-vl-2b.json https://modelscope.cn/models/Qwen/Qwen3-VL-2B-Instruct/resolve/master/tokenizer.json
```

收发双方都调用 [load_tokenizer](src/common/protocol/qwen_tokens.py) 一次，启动时校验文件的 SHA-256。两端应使用同一份文件。替换词表时需同步更新版本、文件摘要和 ID 范围。

1. 发送端用 `tokenizer.encode(text, add_special_tokens=False).ids` 生成整数序列，再调用 `pack_ids(ids)`。
2. 每个 UDP 数据报装一条消息。首字节为版本 2，接下来两字节为载荷字节数，其后每三个字节为一个 ID，多字节字段均为大端。当前示例仅在本机回环地址收发短消息。
3. 接收端用 `unpack_ids(packet)` 校验版本、长度和 ID 范围，再用 `tokenizer.decode(ids, skip_special_tokens=False)` 解码。Qwen 会对文本做 Unicode NFC 规范化，示例同时检查 ID 和规范化后的文本。

例如“机器人发现目标”编码为 `[104354, 99879, 100160]`。原文 UTF-8 为 21 字节，ID 载荷为 9 字节，加上消息头发送 12 字节。示例只统计应用层字节，不含 UDP/IP 等开销。此流程验证文本传输，图像问答还需接入视觉输入和推理模型。

### 自定义词表（版本 1）

在仓库根目录用 Python 3.8 及以上版本运行，依赖仅限标准库。

```powershell
python -m examples.text_demo
python -m examples.text_demo "机器人发现目标" "请确认前方是否有障碍物？"
```

示例在本机用两个 UDP 端口收发消息。发送端调用 `pack_text(指令)`，接收端将完整消息交给 `unpack_text(消息)`。一次发送对应一条消息。双方共用[词表和编解码实现](src/common/protocol/text_tokens.py)。

实验词表将 11 个常用短语各编码为一个字节，其他内容沿用 UTF-8。每条消息另带 1 字节版本号和 2 字节载荷长度。输出的发送字节数包含这 3 字节，不含 UDP、IP 等网络开销或词表分发成本。对比时先看载荷，再看加上消息头后的大小。词表命中少的短句可能比直接发原文更大。

