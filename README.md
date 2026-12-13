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

## 当前状态

仓库包含项目说明和软件目录骨架，暂未加入算法、接口或运行实现。

## 开发说明

语言、依赖、接口细节和运行步骤将在实现方案确定后补充。

第一次认领开发任务时，请按[成员协作指南](docs/collaboration.md)从 Linear 的 `TOK` 团队建立分支、提交 PR 并交接验证结果。使用编程助手时请先读[仓库工作约定](AGENTS.md)。共享接口的讨论和评审记录放在 [Token 契约草案](docs/contracts/token_schema.md)。
