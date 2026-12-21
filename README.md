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

## 文本指令收发实验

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

