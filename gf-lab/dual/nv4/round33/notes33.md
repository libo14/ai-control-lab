## 第 33 轮 · 解释能重建回答，改写解释也能改变回答吗？

[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/report33.html) · [逐层探针](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/probe33.html) · [复现说明](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round33) · [激活与权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r33)

用 32 张新授权图生成 128 题，分别测试四套字母编码、同义改写和图可达性。AB 条件下，模型答对 76 题，末层答案探针答对 91 题。换成 CD、XY、JK，探针都只答对 64 题。换编码后必须重新评估监控器。

32 题回填实验中，重建激活保留了全部原回答，包括 15 个错误。另一次反事实检验中，修改描述里的编码只改变了 2 题，直接换入对应激活改变了 22 题，两组没有重合。重建成功不能证明解释忠实。

在 AB 留出的 64 题上，融合风险排序的 AUROC 为 0.789。复核 13 题截获 24 个错误中的 9 个，未复核部分仍有 14 次误放、1 次误拒。这个小样本实验不支持自动审批。

[完整包](https://github.com/libo14/ai-control-lab/releases/download/inkling-r33/A10-R33-full.zip) · [校验值](https://github.com/libo14/ai-control-lab/blob/main/gf-lab/dual/nv4/round33/SHA256SUMS.txt)

精简包适合分析，工作包含离线报告和脚本。probe 快照仅用于早期结果核对。
