# 团队分工与任务地图

[项目首页](../README.md) · [Linear 看板](https://linear.app/aliothchen/team/TOK/overview) · [领卡和提交](collaboration.md)

本页按任务分配代码位置。负责人、截止时间和实时状态以 Linear 为准。原始角色安排见[项目早期分工记录](planning-history.md)。

## 开发入口

| 方向 | 工作位置 | 验收时交给下一位同学的内容 |
| --- | --- | --- |
| 工程与协作 | [贡献流程](collaboration.md)、[工作流](../.github/workflows/) | 环境、命令、测试结果和 PR 链接 |
| 文本与图片 | [文本协议](../src/common/protocol/)、[视觉编码](../src/client/tokenization/) | 固定指令和图片的 Token 数、样包、接收端回读记录 |
| 语音与视频 | [模态适配](../src/client/tokenization/)、[视频实验](../examples/emu3_video_repro/) | 语音方案待验证。视频带原帧范围、时间戳和分组信息 |
| 选择与传输 | [发送端](../src/client/)、[现有分级原型](../examples/emu3_video_repro/tiered_packet.py) | 两档预算下的选择、实际发送量和丢包日志 |
| 重组、推理与反馈 | [接收端](../src/server/) | 可回读的包、任务答案或缺失组、终止条件 |
| 硬件与实地联调 | [客户端传输](../src/client/transport/)、[服务端传输](../src/server/transport/) | 设备与上层接口说明、同场对照记录 |

## 按里程碑查工单

| 阶段 | 工单（需团队权限） |
| --- | --- |
| P1 · 协作与本地基线 | [1 工作流](https://linear.app/aliothchen/issue/TOK-1) · [2 分支保护](https://linear.app/aliothchen/issue/TOK-2) · [3 分工](https://linear.app/aliothchen/issue/TOK-3) · [5 图像问答](https://linear.app/aliothchen/issue/TOK-5) · [6 论文复现](https://linear.app/aliothchen/issue/TOK-6) · [7 弱网模拟](https://linear.app/aliothchen/issue/TOK-7) · [8 整图基线](https://linear.app/aliothchen/issue/TOK-8) · [25 仓库框架](https://linear.app/aliothchen/issue/TOK-25) |
| P2 · 多模态样包与接口 | [9 协议评审](https://linear.app/aliothchen/issue/TOK-9) · [10 图片](https://linear.app/aliothchen/issue/TOK-10) · [11 文本](https://linear.app/aliothchen/issue/TOK-11) · [12 语音](https://linear.app/aliothchen/issue/TOK-12) · [13 视频](https://linear.app/aliothchen/issue/TOK-13) |
| P3 · 弱网选择、推理与补传 | [14 筛选](https://linear.app/aliothchen/issue/TOK-14) · [15 推理](https://linear.app/aliothchen/issue/TOK-15) · [16 补传](https://linear.app/aliothchen/issue/TOK-16) · [17 对照评测](https://linear.app/aliothchen/issue/TOK-17) |
| P4 · 软硬件联调 | [4 设备](https://linear.app/aliothchen/issue/TOK-4) · [18 链路适配](https://linear.app/aliothchen/issue/TOK-18) · [19 双机联调](https://linear.app/aliothchen/issue/TOK-19) |
| P5 · 展示与汇报 | [20 演示](https://linear.app/aliothchen/issue/TOK-20) · [21 视频](https://linear.app/aliothchen/issue/TOK-21) · [22 网站](https://linear.app/aliothchen/issue/TOK-22) · [23 汇报](https://linear.app/aliothchen/issue/TOK-23) · [24 论文评估](https://linear.app/aliothchen/issue/TOK-24) |
