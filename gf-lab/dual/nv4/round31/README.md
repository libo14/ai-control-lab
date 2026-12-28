# Inkling-2-Mini · 第 31 轮

## 第 31 轮 · 同一层的三次循环怎样影响改答？

[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round31/report31.html) · [复现步骤](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round31) · [下载激活和权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r31)

第 30 轮测试集中抽取 16 张授权图，每张有四种变体。第 17 层第三次执行时，把末词元的激活换成答案编码相反的版本，64 题中有 46 题改答。换成授权关系相反的版本，13 题改答。编码替换让 27 题从对变错，也让 19 题从错变对。这个差异反映输出敏感性，无法据此判断模型在哪一步理解了关系。

在全部 256 道测试题上，按 48 个执行位置取平均，秩一 Tuned Lens 与模型最终选择的一致率从 52.2% 升到 73.5%，标准答案命中率从 50.2% 升到 52.0%。模型自身未更新。下一步应在新图上检验这种差异能否辅助人工审核。

## 12 项研究与对应产物

| 编号 | 问题与范围 | 脚本和文件 |
|---|---|---|
| 01–03 | 12–20 层的 21 个执行位置，逐次替换关系和字母编码 | layer31.py、layer*.npz |
| 04 | 第 15–17 层的 72 个头，第三次循环逐头置零，32 题 | heads31.py、head*.npz |
| 05 | 对比三次循环的注意力和 MLP 输出，64 题 | components31.py、component*.npz |
| 06 | 256 题各 48 个位置，每次记录 8 个专家 | router31.py、route*.npz |
| 07–09 | 正误轨迹、Logit Lens、秩一 Tuned Lens | lens31.py、raw*、tuned*、lens*.pt、verify* |
| 10–12 | 追踪错误、先对后错案例、可交互逐题图 | analyze31.py、explore31.py、report31.py |

每个条件用同批未干预输出作基线。原样回填最大分差为零。路由复跑与第 30 轮有 4/256 题选择不同。探针和 Lens 沿用第 30 轮的测试图，仅作探索性复核。仅比较 A/B 两个词元。模型按 BF16 请求加载，未验证原生 FP4。

## 本地复核

从 [Release](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r31) 下载 Round31-complete.zip 并在独立目录解压即可离线阅读。若要复算，在仓库的本轮目录放入其中的 A10-R31.zip。另从[上一轮](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r30)下载 A10-R30-review.zip，按[上一轮校验表](../round30/SHA256SUMS.txt)校验后将 probes.npz 放入 ../round30/。使用 Python 3.12、NumPy 和 Node.js，在当前目录执行下列命令。请开启 Python 断言，检查点只从可信来源加载。

```bash
python restore31.py c36d4cb333adceeec9a19ecb105ad00ad0fe0bea204510711d908c7b9a19cf26
python analyze31.py
python verify31.py
python report31.py
```

如需从头生成离线读出器，另将 A10-R30-scan.zip 验证后解压至 ../round30/，按 [运行说明](README31.md) 操作。A10 上重新采集用 [Round31.ipynb](Round31.ipynb)。它依赖上一轮持久化目录，可能临时安装依赖和下载约 19.5 GB 模型文件。原始模型权重不在归档内。

## 数组约定
ix 是全局题号，a 最后一维依次是 A、B 分数。干预条件 0、1 为当批基线与原样回填。layer 文件依 targets 顺序列出关系和编码两臂。component 文件先注意力再 MLP，各自依循环顺序排列关系和编码两臂。head 文件依 heads 列出置零头。x 保存未干预的末词元激活。route 文件保存专家编号、权重与最终汇合输入。lens 检查点保留验证集最优步的投影参数及优化器，raw 与 tuned 文件保存全样本输出。轨迹 trajectories31.npz 的 raw、tuned 是 B 减 A。详细指标见 metrics31.json。
