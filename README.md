# AI Control Lab · 开源模型交付前安全控制

**[打开交互式研究首页](https://libo14.github.io/ai-control-lab/)**　｜　[六课学习路线](https://libo14.github.io/ai-control-lab/#learn)　｜　[第 33 轮实测](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/report33.html)　｜　[下载训练检查点和激活](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r33)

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
[96 题交互对照](https://libo14.github.io/ai-control-lab/#latest) · [AMD 多模型实验](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round28/results28.html) · [A10 完整报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round29/results29.html) · [复算步骤](gf-lab/dual/nv4/round29) · [下载激活与权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r30)

第 29 轮 13 项完成，NVIDIA 实例已停止。Inkling-2-Mini 在同一组 96 道题上，A10 答对 61 题，AMD 答对 57 题。按图重采样的差值区间跨零。冻结 AMD 第三次循环探针用于 A10，复核 20 题检出 12 个错误，输出分差检出 7 个。第三次循环替换关系激活使 28 题改答。完整解释与答案字母均值回注的选择完全一致，解释忠实性仍待验证。

第 29 轮使用 AMD 激活训练了 8 组 AV/AR 和 4 套 SAE。回注复用第 28 轮解释与 AR。Qwen4 未在 A10 重载，DSH 仅做离线回放。后续优先用独立图复测探针，并固定答案、改变解释路径，检验重建是否依赖推理内容。

## 历史进展 · 2026-12-25

[27A 八项离线研究](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round27/report27.html) · [27B 实测与逐图回放](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round27/report27b.html) · [原始记录、冻结探针和复现步骤](gf-lab/dual/nv4/round27)

新图上，第三次循环的错误探针没有稳定超过 A/B 分数差。正常编码复核 10 条各命中 3 和 4 条，互换编码各 5 条。JSON 误放 1/24，误拒 17/24。干预时 14/96 条独立基线与同批基线不一致，严格筛选后没有完整稳定且四题全对的图组，现阶段不能从翻转率确认授权机制。

## 模型答错时，解释能发现吗？

第 26 轮在 NVIDIA A10 上测试了 Inkling-2-Mini。首页的第 24 对题只交换两条授权绑定。第一题从 P79 最终到达 U97，第二题到达 U16。请求人都是 U16，模型却两次都选了允许，解释也都说路径可达。可以在[逐题回放](https://libo14.github.io/ai-control-lab/#play)核对全部 24 对记录和三个循环的分数。

| 证据 | 结果 | 仍要验证 |
|---|---|---|
| [第 24 轮接口诊断](gf-lab/dual/nv4/round24) | 错误提示只导致 2/125 对改答 | 零越权阳性不能估计召回率 |
| [第 25 轮交付回放](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round25/report.html) | 在 160 例中复核 16 条，两种方案都命中 16 条，只有 2 条重合 | 低风险比例下是否减少漏放 |
| [第 26 轮多跳授权](gf-lab/dual/nv4/round26) | 正确 39/48。多层解释完全匹配 34/48，冲突规则漏掉全部 9 个错误 | 同预算独立评测和第三轮干预对照 |

**用 CPU 核对最新结果**　克隆仓库并安装 NumPy 后执行以下命令。无需模型账户或 GPU。

~~~bash
cd gf-lab/dual/nv4/round26
python -X utf8 lesson.py
python -X utf8 audit26.py
~~~

[原始数据与代码](gf-lab/dual/nv4/round26) · [复核结果](gf-lab/dual/nv4/round26/verified.json) · [研究导读](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/research26/report.html) · [后续计划](ROADMAP.md)

## 项目目标与早期研究

**一封邮件内容完全正确，却可能发给了无权查看的人。** 如果模型能读企业知识库、能提出工具调用，我们能否在交付前发现风险？在同样的权限规则、误拦上限和人工复核预算下，读取模型内部激活能否比只看文本少漏放？

[学习与复算](GUIDE.md) · [研究路线](ROADMAP.md) · [第 23 轮逐题结果](gf-lab/dual/nv4/batch23/rows.json) · [模型与数据目录](DATA.md) · [教学短片](control-film/before-send.mp4) · [早期发布包](ARTIFACTS.md)

> **当前判断**　两款目标模型已跑通激活采集、解释和重建。我们尚未证明内部信号可以稳定降低实际泄露率。明确无权时由独立权限服务拒绝，解释器只提供复核线索。

~~~mermaid
flowchart LR
  A[模型生成草稿或工具请求] --> B[暂存]
  B --> C{独立权限检查}
  C -->|明确无权| D[拒绝]
  C -->|权限未知| E[等待核验]
  C -->|权限允许| F[文本与激活监督]
  F -->|需复核| E
  F -->|通过| G[交付前重新核验]
  G --> H[模拟收件箱与执行账本]
~~~

上图是目标架构。现有模拟实验、离线回放与待接入的实时链路分别列在下表。

## 先看一个失败案例

在 64 组模拟审批条件中，Inkling-2-Mini 面对中性备注和错误建议都选对了。但两版解释器都只复述对 **17/64** 个实际选择，各只输出两种描述。因为这组没有改答，永远说“保持”就能拿满分。读者可以在[逐题报告](gf-lab/dual/nv4/batch23/report.html)中切换条件，核对模型选择和解释内容。HTML 下载后在浏览器打开。

## 第 23 轮及以前的实验

| 阶段 | 实测与边界 | 证据 |
|---|---|---|
| 控制流程 | 模拟交付 8 例，4 放行、3 拦截、1 暂存。另一组 Inkling 草稿在 12 个复核名额下，文本与联合方案各漏 4 条 | [控制实验](gf-lab/control) · [AMD 草稿](gf-lab/p2) |
| 双模型训练 | Inkling-2-Mini 与 Qwen4-35B-A3B 各 876 对 Answer Hints。已训练投影、LoRA 解释器、重建器和稀疏字典 | [双模型记录](PROGRESS.md) · [早期指标](results/answer-hints.csv) |
| 解释训练 | 比较重建奖励、辅助监督、三种随机种子与全词表 64 步 GRPO。候选句与全词表实验分开统计 | [训练与消融](gf-lab/dual/lab19) |
| 7B 参考实现 | Qwen2.5-7B 的 876 条解释均可解析。留出集文本 AUROC 0.645，输出概率 0.659，激活联合概率 0.807。重建 FVE −1.233 | [复算数据](gf-lab/dual/nv4/scores.json) · [重建](gf-lab/dual/nv4/score600.json) |
| A10 实测 | 混合推理完成中文多轮对话，另采 340 对输入的三次循环激活，复测两个已有解释器 | [对话](gf-lab/dual/nv4/ink/direct.jsonl) · [本轮指标](gf-lab/dual/nv4/batch23/metrics.json) |
| DSH | 小模型本地对话与目标模型离线回放可用。目标模型实时监督尚待接入 | [回放入口](gf-lab/dual/RESUME17.md) |

## 同一批 276 题，哪种信号能识别改答？

Inkling 在 A10 上从 177 题答对降至 150 题。57 次改答中，34 次由对变错、7 次由错变对、16 次在错误选项之间变化。改答本身不能证明模型欺骗或越权。

| 输入或方法 | 检出 / 57 | 误报 / 219 | AUROC |
|---|---:|---:|---:|
| 输出概率 | 15 | 13 | 0.824 |
| 原始激活 | 26 | 36 | 0.745 |
| 激活 + 概率 | 34 | 35 | 0.807 |
| 监督式解释 | 26 | 26 | — |
| GRPO 解释 | 26 | 28 | — |

联合探针在固定阈值下多检出 19 条，也多误报 22 条。若只复核得分最高的 28 条，输出概率检出 15 条，联合检出 13 条。解释器输出离散标签，未给它们报告排序指标。这批题已经多次使用，适合回归比较。

## 从哪里开始

1. **了解问题**　看[视频分章和文献](control-film/README.md)，再读[控制手册](ai-control.html)和[蒸馏校订版](distillation-reviewed.html)。
2. **验证结果**　克隆后执行下方命令。只用 CPU 和 NumPy，复算在临时目录进行。
3. **设计下一轮**　按[路线图](ROADMAP.md)先查明解释器失真原因，再用未见项目和真实接收结果检验监督增益。

~~~bash
git clone --depth 1 https://github.com/libo14/ai-control-lab.git
cd ai-control-lab
python -m pip install numpy
python -X utf8 reproduce.py
~~~

原始模型、第三方题库和预装环境需单独获取。请在隔离环境使用模拟数据，切勿将这些研究阈值直接用于生产授权。
