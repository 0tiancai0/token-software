# 复核清单

[首页](../README.md) · [图文手册](emu3.md) · [视频手册](../examples/emu3_video_repro/README.md) · [PR 模板](../.github/pull_request_template.md)

在仓库根目录运行。以下命令中的 `python` 指当前环境的解释器。在 Windows 上可以直接写 `.venv\Scripts\python.exe`。

## 每个 PR 都能运行

```shell
python -S -m examples check
python -S -m unittest discover -s tests/unit -p test_emu3_packet.py
python -S -m unittest examples.emu3_video_repro.test_video_packet
python -S -m unittest discover -s tests/integration
```

`-S` 禁用第三方包。检查覆盖内置词表、ET01 图文包、EV01 视频包、旧导入路径、跨模块回读、截断包和非法输入。GitHub Actions 在 [offline-tests.yml](../.github/workflows/offline-tests.yml) 执行同一组命令。另一个 [PR 正文检查](../.github/workflows/pr-metadata.yml) 只核对工单编号、验证步骤和结果。

## 修改了分词器或图文路径

先按[图文手册](emu3.md)准备依赖和词表。纯文本验证无需下载视觉权重。

```shell
python -m examples setup --text-only
python -m unittest discover -s tests/unit
python -m examples emu3 --text "机器人发现目标" --out outputs/text
python -m examples inspect outputs/text/packet.bin
python -m examples emu3 --read outputs/text/packet.bin --out outputs/receiver
```

文本 ID 应为 `[104354, 99879, 100160]`。ID 共 9 B，ET01 包共 28 B。把第一条命令的 `--text-only` 去掉可以准备视觉权重。再在编码命令加入 `--image 本地图片路径`，另选输出目录，核对网格尺寸与重建图片。接收端只使用二进制包和同版本模型。

## 修改了视频或弱网实验

在[视频实验环境](../examples/emu3_video_repro/README.md)中执行。测试会在本机创建 UDP 端口，无需显卡。完整视频编码对比另需 FFmpeg 和权重。

```shell
python -m unittest discover -s examples/emu3_video_repro -p "test_*.py"
python -m examples video --help
python -m examples retransmit --help
python -m examples weaknet --help
```

记录模式、分辨率、抽帧率、随机种子、带宽、时延、丢包率、前向和反馈字节数。请明确区分模拟回调和实际大模型推理。复核协议时再看[视频侧提案](../examples/emu3_video_repro/VIDEO_CONTRACT_PROPOSAL.md)。

## 提交前

- 用 `git diff --cached --stat` 核对提交清单，确认不含本地配置、模型和未授权素材。
- 在 PR 写明运行环境、输入、命令、结果以及未验证的部分。两端改动要附同一份最小样包的回读结果。
- 另一位成员按同一命令复核。合并后再核对 Linear 关联和状态，避免单靠正文检查判断功能完成。
