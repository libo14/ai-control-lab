# 实验进度

## 第 33 轮 · 解释能重建回答，改写解释也能改变回答吗？

[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/report33.html) · [逐层探针](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/probe33.html) · [复现说明](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round33) · [激活与权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r33)

用 32 张新授权图生成 128 题，分别测试四套字母编码、同义改写和图可达性。AB 条件下，模型答对 76 题，末层答案探针答对 91 题。换成 CD、XY、JK，探针都只答对 64 题。换编码后必须重新评估监控器。

32 题回填实验中，重建激活保留了全部原回答，包括 15 个错误。另一次反事实检验中，修改描述里的编码只改变了 2 题，直接换入对应激活改变了 22 题，两组没有重合。重建成功不能证明解释忠实。

在 AB 留出的 64 题上，融合风险排序的 AUROC 为 0.789。复核 13 题截获 24 个错误中的 9 个，未复核部分仍有 14 次误放、1 次误拒。这个小样本实验不支持自动审批。

## 第 31 轮 · 同一层的三次循环怎样影响改答？

[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round31/report31.html) · [复现步骤](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round31) · [下载激活和权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r31)

第 30 轮测试集中抽取 16 张授权图，每张有四种变体。第 17 层第三次执行时，把末词元的激活换成答案编码相反的版本，64 题中有 46 题改答。换成授权关系相反的版本，13 题改答。编码替换让 27 题从对变错，也让 19 题从错变对。这个差异反映输出敏感性，无法据此判断模型在哪一步理解了关系。

在全部 256 道测试题上，按 48 个执行位置取平均，秩一 Tuned Lens 与模型最终选择的一致率从 52.2% 升到 73.5%，标准答案命中率从 50.2% 升到 52.0%。模型自身未更新。下一步应在新图上检验这种差异能否辅助人工审核。

## 第 30 轮 · 新图上的错误探针、结构解释与干预

[交互式实验报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round30/results30.html) · [复现指南](gf-lab/dual/nv4/round30/README.md) · [实验归档](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r30) · [逐题记录](gf-lab/dual/nv4/round30/cases.jsonl)

Inkling-2-Mini 在 256 道独立留出题中答对 146 题。每种编码复核 25 题，输出分差、冻结 AMD 探针和新训练的探针分别发现 28、27、41 个错误。旧探针的整体排序优于分差，固定预算下的优势未复现。新探针使用了同分布的训练图，仍需跨任务验证。

全层共 48 个采集位置，第三次循环的第 15 层由验证集选中。第 17 层对字母编码替换更敏感。禁写答案的结构解释回注后，改变深度有 56 题改答，改变起始边半区有 3 题改答。8192 宽度的 SAE 未改善 4096 宽度的重建结果。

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


