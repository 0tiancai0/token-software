# 软件架构与代码入口

[首页](../README.md) · [协议评审](contracts/token_schema.md) · [复核清单](testing.md)

## 一条任务如何经过系统

```mermaid
flowchart LR
    A["文本 / 图片 / 视频"] --> B["发送端编码"]
    B --> C["组包与校验"]
    C --> D["文件或本机 UDP"]
    D --> E["接收端回读"]
    E --> F["文本与媒体重建"]
    E -.-> G["任务推理"]
    G -.-> H["选择缺失信息"]
    H -.-> C
```

实线是当前可以复跑的处理路径。虚线是任务级闭环，现有视频实验提供本机模拟和可插拔回调。后续需要独立验证真实推理、双端反馈和无线链路。

## 各层职责

| 层 | 已有入口 | 维护边界 |
| --- | --- | --- |
| 发送端 | [图像与视觉底座](../src/client/tokenization/emu3_vision.py)、[视频编码](../src/client/tokenization/video/emu3.py) | 校验模型、统一 RGB 和 8 像素对齐。视频保留逐帧、独立片段、连续时序三条路径 |
| 传输 | [本机 UDP 回环](../src/client/transport/loopback.py) | 单个 IPv4 数据报最多 65,507 B。这里只验证收发字节，未模拟真实无线环境 |
| 共享协议 | [文本](../src/common/protocol/text_tokens.py)、[图文 ET01](../src/common/protocol/emu3_packet.py)、[视频 EV01](../src/common/protocol/video_packet.py) | 管理二进制编码、合法范围、长度和校验。解析包时无需模型权重 |
| 接收端 | [整包检查](../src/server/reassembly/inspect_packet.py) | 校验后给出任务 ID、字节数、视觉网格和时间范围。文本内容和图片重建由具体实验调用分词器完成 |
| 实验 | [统一命令入口](../examples/__main__.py)、[视频复现](../examples/emu3_video_repro/) | 负责命令行、评测和输出。EV02、EF01 与选择策略保留在实验目录，等待接口评审 |

## 依赖方向

- 命令入口调用发送端、接收端和共享模块。核心代码不依赖 `examples/`。
- 旧路径 `examples.emu3_video_repro.video_codec` 和 `video_packet` 转发到核心实现。新增代码直接从 `src` 引入。
- 图像与视频共用同一份权重清单、校验逻辑和图像预处理。改动任一项时同时跑图像和视频测试。
- 发送端的采集、筛选以及接收端的推理、反馈目录是后续接入位置。对应任务见[分工地图](project-division.md)。

## 对比实验记录

同一输入保持帧序列、分辨率和问题一致。分开报告首包、补传、回传、总字节和任务正确性。二进制包大小不含 IP 和 UDP 头。模拟链路时间与模型实际耗时分开记录。
