# 实验进度

## 2026-12-27 · 第 28–29 轮
[96 题交互对照](https://libo14.github.io/ai-control-lab/#latest) · [AMD 多模型实验](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round28/results28.html) · [A10 完整报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round29/results29.html) · [复算步骤](gf-lab/dual/nv4/round29) · [下载激活与权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r29)

第 29 轮 13 项完成，NVIDIA 实例已停止。Inkling-2-Mini 在同一组 96 道题上，A10 答对 61 题，AMD 答对 57 题。按图重采样的差值区间跨零。冻结 AMD 第三次循环探针用于 A10，复核 20 题检出 12 个错误，输出分差检出 7 个。第三次循环替换关系激活使 28 题改答。完整解释与答案字母均值回注的选择完全一致，解释忠实性仍待验证。

第 29 轮使用 AMD 激活训练了 8 组 AV/AR 和 4 套 SAE。回注复用第 28 轮解释与 AR。Qwen4 未在 A10 重载，DSH 仅做离线回放。后续优先用独立图复测探针，并固定答案、改变解释路径，检验重建是否依赖推理内容。

## 2026-12-25 · Inkling-2-Mini 第 27 轮

A10 实测结束，魔搭控制台已确认 NVIDIA 实例停止。共测试 24 张新图、96 个字母条件，每个条件运行 11 组干预对照，共 1,056 条记录。[实验报告与复算步骤](gf-lab/dual/nv4/round27) · [产物与校验值](ARTIFACTS.md)

每组 48 条中优先复核 10 条，冻结探针与输出分差基线在正常编码下分别检出 3 和 4 个错误，在互换编码下均检出 5 个。探针在新图上没有稳定优势。下一步将固定填充方式和批次组成，排查批处理对预测的影响。

原始归档的 49 个成员已通过完整性检查。在独立解压目录中运行六个本地复算脚本，生成的 JSON 与仓库记录一致。

## 2026-12-24 · A10 第 24–26 轮

[接口诊断](gf-lab/dual/nv4/round24) · [干预与交付](gf-lab/dual/nv4/round25) · [第 26 轮六项实测](gf-lab/dual/nv4/round26)。第 26 轮已回读 106 份文件，单位置与多层 AV/AR 各训练 150 步。解释冲突未检出 9 条错误。下文为早期记录。

## 2026-12-17 历史快照

> 本页保留当时的计划与结果。7B 推理、GRPO 与 A10 复测已经推进，请看 [当前进度](README.md)。


