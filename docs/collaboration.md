# 从一张 Linear 工单到一个 GitHub PR

[项目首页](../README.md) · [任务地图](project-division.md) · [复核清单](testing.md) · [团队手册](https://linear.app/aliothchen/document/tok-团队开发系统与使用指南-8b1b7f346605)

在 Linear 的 **Token-Embodied MAS** 团队选择带 `TOK` 编号的工单。那里记录任务负责人、前置条件和验收标准。本仓库保存代码、公开的接口约定、测试和审查记录。

## 认领与分支

1. 在 `Todo` 找到可开工的任务，检查阻塞项并把 Assignee 设为自己。先写明可改路径、输入输出和一项可复核的验收步骤。标有 `agent:ready` 的任务已经整理好这些信息。
2. 从工单的 **Copy git branch name** 复制分支名。在干净的工作区执行 `git fetch origin`，再执行 `git switch -c <分支名> origin/main`。并行处理两张卡时，各用一个分支和工作区。
3. 确认工单进入 `In Progress`。把任务交给本地编程助手时，让它先读仓库根目录的 `AGENTS.md`、工单和相关契约，列出要动的文件，再开始实现。

成员可在支持远程 MCP 的客户端连接 `https://mcp.linear.app/mcp`，用自己的 Linear 身份登录并试读一张有权查看的工单。[Linear MCP 设置](https://linear.app/docs/mcp)

## 目录与公共接口

| 任务范围 | 起始目录 |
| --- | --- |
| 文本、语音、图像或视频 Token 化 | `src/client/tokenization/`，不同模态按工单建立子目录 |
| 任务相关的 Token 筛选与组包 | `src/client/selection/` |
| 上层链路适配 | `src/client/transport/`、`src/server/transport/` |
| 接收端整理、推理和定向补传 | `src/server/reassembly/`、`src/server/inference/`、`src/server/feedback/` |
| 双端共享的协议与数据结构 | `src/common/protocol/`、`src/common/schemas/` |
| 测试与演示入口 | `tests/unit/`、`tests/integration/`、`examples/` |

需要调整上下游接口时，用 `type:contract` 工单写出受影响的模块和迁移办法。评审者应能用同一份最小样例复现发送和接收两端的结果。[软件架构](architecture.md) · [Token 契约草案](contracts/token_schema.md)

## 提交与复核

1. 运行验收命令，或执行设备、文档类工单写明的人工步骤。保留能区分成功与失败的结果，例如收到的分组数或应出现的字段。
2. 推送任务分支，向 `main` 开 PR。模板首行中的占位编号要替换成实际工单号，保留独立的一行 `Closes TOK-<实际编号>`。在“验证步骤”和“验证结果”各写入实际内容，公开 PR 中使用可公开的证据。
3. 请另一位成员按工单边界核对改动、契约与样例，重跑验收并留下结论。作者修复问题后更新同一 PR。文档类改动也可写明逐项核对的路径和实际发现。
4. 核对 PR 是否已出现在 Linear 工单中，进入评审时应为 `In Review`，合入 `main` 且验收通过后应为 `Done`。若原生关联尚未生效，在卡片附上 PR 链接并手动更新状态。未合并即关闭的 PR，交由负责人决定继续或取消。[Linear 的 GitHub 集成说明](https://linear.app/docs/github)

GitHub Actions 的 **Linear issue and verification** 检查读取 PR 正文，校验编号格式和两个验收小节是否已填写。审查者打开真实工单核对编号，并复现卡内验收步骤。

## 可复制的助手指令

- **开工**　读取这张 TOK 工单、仓库工作约定及相关契约。列出要改的文件、输入输出与验证方法，并指出缺少的前置条件。
- **提交**　运行工单的验收步骤，把命令和实测结果填进 PR 模板，检查分支和 diff。关联实际工单号，列出未验证项。
- **审查**　对照工单允许目录和契约审查此 PR，复现验收步骤。请把需要修改的地方定位到文件和行号。
