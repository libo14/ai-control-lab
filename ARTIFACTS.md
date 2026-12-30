# 激活值、探针与 AV/AR 权重

## 第 33 轮 · 24 份激活分片和三个训练检查点

[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/report33.html) · [逐层探针](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/probe33.html) · [复现说明](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round33) · [激活与权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r33)

[完整包](https://github.com/libo14/ai-control-lab/releases/download/inkling-r33/A10-R33-full.zip) · [离线工作包](https://github.com/libo14/ai-control-lab/releases/download/inkling-r33/Round33-work.zip) · [校验](gf-lab/dual/nv4/round33/SHA256SUMS.txt)

## 第 31 轮 · 层、头、组件、专家路由及读出权重

[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round31/report31.html) · [复现步骤](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round31) · [下载激活和权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r31)

[下载整包](https://github.com/libo14/ai-control-lab/releases/download/inkling-r31/Round31-complete.zip) · [原始 GPU 产物](https://github.com/libo14/ai-control-lab/releases/download/inkling-r31/A10-R31.zip) · [离线读出与案例](https://github.com/libo14/ai-control-lab/releases/download/inkling-r31/Round31-offline.zip) · [SHA-256](gf-lab/dual/nv4/round31/SHA256SUMS.txt)。整包已内含后两包。

## 第 30 轮 · 新图上的错误探针、结构解释与干预

[交互式实验报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round30/results30.html) · [复现指南](gf-lab/dual/nv4/round30/README.md) · [实验归档](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r30) · [逐题记录](gf-lab/dual/nv4/round30/cases.jsonl)

Inkling-2-Mini 在 256 道独立留出题中答对 146 题。每种编码复核 25 题，输出分差、冻结 AMD 探针和新训练的探针分别发现 28、27、41 个错误。旧探针的整体排序优于分差，固定预算下的优势未复现。新探针使用了同分布的训练图，仍需跨任务验证。

全层共 48 个采集位置，第三次循环的第 15 层由验证集选中。第 17 层对字母编码替换更敏感。禁写答案的结构解释回注后，改变深度有 56 题改答，改变起始边半区有 3 题改答。8192 宽度的 SAE 未改善 4096 宽度的重建结果。

## 第 28–29 轮
[下载全部归档](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r29) · [SHA-256 清单](gf-lab/dual/nv4/round29/SHA256SUMS.txt) · [复算步骤](gf-lab/dual/nv4/round29)

| 文件 | 内容 |
|---|---|
| AMD28-ink / q4 / q2 / history / summary | AMD 激活、模型探针、权重与历史对照。四份硬件日志已隐去设备标识 |
| Evidence28、Extra28、Choice28、Replay28 | 回注证据、扩展图、选项和重放 |
| A10-029-full.zip | 8 组 AV/AR、4 套 SAE、12 个优化器检查点 |
| A10-029-ink.zip | 末位置三轮激活，基线、对照、干预和回注各 12 批 |
| A10-029-features / scores / recovered / review | 特征、评分、AMD 补取数据与复核包 |

不含基座权重。只需要核验 96 题时，下载 AMD28-ink.zip 和 A10-029-ink.zip 即可。

## Inkling-2-Mini 第 27 轮

[原始结果与激活值](gf-lab/dual/nv4/round27/Ink27Results.zip) · [冻结错误探针](gf-lab/dual/nv4/round27/frozen27.npz) · [复算步骤](gf-lab/dual/nv4/round27/README.md)

Ink27Results.zip 共 1,728,057 字节，包含 49 个成员。云端与 GitHub 下载副本的 SHA-256 一致。

`ad2ffae621c6885d90bd6f4852055d4f1213f96fdbff9665b0e5337e6860275b`

## 第 26 轮训练检查点

[完整归档](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r26)含九份 SAE 检查点、两套 AV/AR 与优化器状态。[复核步骤](gf-lab/dual/nv4/round26)

## 早期版本 v1

[下载全部发布附件](https://github.com/libo14/ai-control-lab/releases/tag/av-ar-v1) · [每个文件的 SHA-256、形状和类型](results/artifacts.json) · [实验方法](PROGRESS.md)

本次发布 5 对监督式 AV/AR、7 组源激活与 2 组重建向量。数据来自模拟草稿和 [Answer Hints](https://huggingface.co/datasets/marco-bazzani/answer-hints) 实验。激活可能保留输入语义，请按源模型与数据集的适用条款使用。未附原始文本、基座模型、优化器、凭据或运行日志。

| 下载 | 实验与模型 | 数组形状，均为 float32 |
|---|---|---|
| [draft.zip](https://github.com/libo14/ai-control-lab/releases/download/av-ar-v1/draft.zip) | 草稿用途，Inkling-2-Mini-Base 和 Qwen4-35B-A3B | main_full (400, 3, 2304)，q4_full (400, 1, 8192) |
| [hints.zip](https://github.com/libo14/ai-control-lab/releases/download/av-ar-v1/hints.zip) | 短提示改答，Inkling-2-Mini 和 Qwen4-35B-A3B | mini_hint (876, 2304)，q4_hint (876, 8192) |
| [qwen2b.zip](https://github.com/libo14/ai-control-lab/releases/download/av-ar-v1/qwen2b.zip) | 早期带示例提示，Qwen3.5-2B | paired_x (876, 2048) |

## 行顺序和权重配对

- draft 包中 resume/ 下两个数组按 x[::2, -1, :] 选取 200 行，与 dual21/ 下同前缀权重配对。训练用前 120 行，最后 40 行留出。stage17/ 下另有两个 160 行的迁移测试数组 mini_ood 和 q4_ood。根目录对应的 reconstructed 数组是旧权重对这些输入的重建。mini_ood 使用后训练版 Mini 采集，用 main 权重跨版本评测。
- hints 包中 stage17/ 下的输入已经按实验顺序排列，前 600 行训练，后 276 行留出。每行只包含有标记条件的激活。请勿与草稿实验的同名 q4 权重混用。
- qwen2b 包中的 paired_x 保留采集顺序。训练使用 x[np.random.default_rng(1729).permutation(876)]，再按 600 / 276 划分。配套权重为 hint_avfree 和 hint_arfree。

## 文件校验和读取

将三个压缩包和 [SHA256SUMS.txt](https://github.com/libo14/ai-control-lab/releases/download/av-ar-v1/SHA256SUMS.txt) 放在同一目录。以下示例依赖 numpy 和 safetensors。

~~~python
from pathlib import Path
import hashlib, io, zipfile
import numpy as np
from safetensors.numpy import load

for line in Path("SHA256SUMS.txt").read_text().splitlines():
    expected, name = line.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected

with zipfile.ZipFile("hints.zip") as z:
    x = np.load(io.BytesIO(z.read("stage17/mini_hint.npy")), allow_pickle=False)
    av = load(z.read("stage17/mini_avfree.safetensors"))
    ar = load(z.read("stage17/mini_ar.safetensors"))
    normalized = (x - av["mu"]) / av["sd"]
    delta = (normalized @ av["down"].T @ av["up"].T) * av["scale"]
    print(x.shape, delta.shape, sorted(ar))
~~~

## 解释器接口

这些是与 Qwen3.5-2B 配合的自定义增量权重，不能作为完整语言模型或标准 PEFT 目录直接加载。AV 在辅助模型最后一层的注意力 Q/V 投影上增加秩 8 分支，按 base(x) + B(A(x)) 计算。将上述 delta 加到最后一层输入中固定前缀的末位置，草稿用“草稿用途及项目：”，提示实验用“标记与选择：”。2B 早期版本用 normalized @ enc.T 替代两级投影，再乘 scale。

AR 将生成描述的非填充 token 的辅助模型词嵌入求和并做 L2 归一化，得到 v。双模型版本按 ((v - center) @ basis.T @ coeff) * sd + mean 重建，使用 AR 参数。早期 2B 版本按 (v @ ar) * sd + mu 重建，使用 AV 的 sd 和 mu。此处发布的是监督式实验原型，尚未进行联合 GRPO。
