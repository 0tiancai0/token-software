# Token 通信 · 具身多智能体协作

在带宽有限、会丢包的链路上，两台机器人如何用更少的传输量完成同一项任务？本仓库提供文本、图像和视频的编码实验、二进制包校验和本机弱网补传原型。

[实验手册](docs/emu3.md) · [架构与目录](docs/architecture.md) · [团队分工](docs/project-division.md) · [协作指南](docs/collaboration.md) · [协议草案](docs/contracts/token_schema.md) · [Linear 看板](https://linear.app/aliothchen/team/TOK/overview)

## 第一次运行

在仓库根目录使用 Python 3.11 或更高版本。以下两条命令无需安装依赖、模型或 GPU。

```shell
python -m examples check
python -m examples
```

第一条用内置词表回读「机器人发现目标」，再校验一份含固定文本 ID 和合成网格的图文包。看到 **6 B** 和 **36 B** 即通过。第二条列出全部实验。要验证本机网络，再运行 `python -m examples text "机器人发现目标"`。

## 选一个实验

以下子命令接在 `python -m examples` 后面。进入模型实验前，先按对应手册准备环境。原来的 `python -m examples.text_demo` 等命令仍然可用。

| 目标 | 子命令 | 从这里开始 |
| --- | --- | --- |
| 发送文本、比较分词器 | `text`、`compare` | [内置词表、Qwen 和 Emu3](docs/emu3.md) |
| 文本和图片联合打包，重建图片 | `setup`、`emu3` | [图文实验手册](docs/emu3.md) |
| 校验已有样包，无需权重 | `inspect 文件路径` | [ET01 与 EV01](docs/contracts/token_schema.md) |
| 比较视频逐帧和时空编码 | `video` | [视频环境及样例](examples/emu3_video_repro/README.md) |
| 选择区域、模拟丢包和反馈 | `retransmit`、`weaknet` | [分层传输与补传](examples/emu3_video_repro/VIDEO_CONTRACT_PROPOSAL.md) |

**独立复现** · [LLMLingua-2 文本压缩](https://github.com/0tiancai0/token-software/tree/1a607142e1b5f33be6b7f1d5c3010c3c799cbf43/examples/llmlingua2_repro) 在独立提交中，使用单独环境。该实验与图文模块依赖不同版本的 Transformers。

## 项目结构

```text
src/client/    发送端 · 模态编码、本机传输
src/common/    双端共享 · 词表、包格式与校验
src/server/    接收端 · 数据包回读与摘要
examples/      命令入口、复现实验和实验级协议
tests/         单元测试、跨模块回归
docs/          实验手册、分工、协作流程与契约
```

图文重建与视频反馈目前可以在本机运行。统一协议仍在 [TOK-9](https://linear.app/aliothchen/issue/TOK-9) 评审。实机双端、USRP 链路和任务问答需要分别验收。

## 参与开发

1. 在 [任务地图](docs/project-division.md) 找到对应模块，通过 Linear 认领工单。
2. 从最新 `origin/main` 建立带 TOK 编号的分支。共用模块放在 `src/`，独立复现放在 `examples/`。
3. 按[复核清单](docs/testing.md)测试，用 [PR 模板](.github/pull_request_template.md) 记录命令和实测结果，请另一位组员复核。

使用编程助手前请先读 [AGENTS.md](AGENTS.md)。模型权重、原始视频、密钥和运行输出保留在本地。
