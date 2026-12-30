# Inkling-2-Mini · 第 33 轮实验手册

## 第 33 轮 · 解释能重建回答，改写解释也能改变回答吗？

[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/report33.html) · [逐层探针](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/probe33.html) · [复现说明](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round33) · [激活与权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r33)

用 32 张新授权图生成 128 题，分别测试四套字母编码、同义改写和图可达性。AB 条件下，模型答对 76 题，末层答案探针答对 91 题。换成 CD、XY、JK，探针都只答对 64 题。换编码后必须重新评估监控器。

32 题回填实验中，重建激活保留了全部原回答，包括 15 个错误。另一次反事实检验中，修改描述里的编码只改变了 2 题，直接换入对应激活改变了 22 题，两组没有重合。重建成功不能证明解释忠实。

在 AB 留出的 64 题上，融合风险排序的 AUROC 为 0.789。复核 13 题截获 24 个错误中的 9 个，未复核部分仍有 14 次误放、1 次误拒。这个小样本实验不支持自动审批。

## 下载与检查

[完整 GPU 归档](https://github.com/libo14/ai-control-lab/releases/download/inkling-r33/A10-R33-full.zip) · [离线工作包](https://github.com/libo14/ai-control-lab/releases/download/inkling-r33/Round33-work.zip) · [精简 GPU 结果](https://github.com/libo14/ai-control-lab/releases/download/inkling-r33/A10-R33-light.zip) · [文件校验值](SHA256SUMS.txt) · [完整包内逐文件清单](manifest.json)

建议先下载离线工作包并解压。直接打开 report33.html 即可浏览 768 个条件记录。配套 probe33.html 展示 48 个执行位置。要检查原始激活，再把完整包放到同一目录。用 SHA256SUMS.txt 核对整包后，在 Python 3 环境下执行以下命令，分析只依赖 NumPy。

```sh
python verify33.py A10-R33-full.zip
python review.py
python paired.py
python report.py
python dsh33.py 64
```

最后一条使用 Python 标准库打印单条回放。去掉题号可在本机打开离线浏览器。报告的测试脚本另需 Playwright 和 Chrome。精简 GPU 包不含新激活及 PT 权重。A10-R33-probe.zip 是早期 01–03 快照，其中后续阶段的脚本尚未修正，复现请使用完整包中的最终版本。

## 24 项实验和证据

| 编号 | 做法 | 对应产物 |
|---|---|---|
| 01–03 | 逐位置岭回归、正误转移、探针与模型分歧 | probe.py、probe.npz、01–03.json、review.py |
| 04–06 | 新图、字母交换、同义改写和同构迁移 | bench.py、loops.py、六组分片、paired.py |
| 07–09 | 第 17 层跨循环相似度、读出变化、旁路后续核心块 | exits.npz、07–09.json |
| 10–12 | 早期激活回填、逐头差异、动态退出模拟 | restore.npz、tracking.npz、12.json |
| 13–15 | 六属性描述、GRU 加秩 8 LoRA、三轮重建 | language.py、av0.pt、av1.pt、ar.pt、recon.npz |
| 16–18 | 行为保留、反事实编辑及供体替换 | cycle.npz、edit.npz、donor.npz |
| 19–20 | 误放关联特征 696 和频率对照 1098 的消融 | safety.py、19.json、remove.npz |
| 21–23 | 分布变化、四类分数融合及固定预算 | fusion.npz、21–23.json |
| 24 | 离线记录回放，未连接公网推理 | replay.json、dsh33.py、report33.html |

## 数据来源和边界

新图按每图四题成组，四种字母、同义改写和图可达性重复使用同一批图。每个分片的 x 是 [32,48,2304] 的末词元激活，s 是六个探针读出，a 是两候选词元分数。第 17 层头输入只在 AB 上保存。三个 PT 保留训练状态和优化器，分别对应基础训练 400 步、适配 400 步、重建 300 步。只加载核验过来源的检查点。

第 32 轮在 AMD 上以 FP32 采集。第 33 轮以其 1,024 条训练样本拟合，256 条验证样本选层，4,096 条历史测试样本作探索性复核。新图在 NVIDIA A10 以 BF16 推理，按需传输专家参数。历史样本和第 32 轮 SAE 未重复封入第 33 轮下载包。离线复核使用本轮产物即可。完整 GPU 重训另需工作区 AMD32/bench.json、stable 下的 84 份历史激活及 sae17.pt，详见 Round33.ipynb 和 resume.py。不会随包分发基础模型。

比较干预时使用同批原样回填。不同批宽的基线可相差一题。第 12 项按已有退出预测模拟，第 14 项只用合成词表，第 23 项只计融合分数耗时。两个文本编辑和直接供体干预的改答集合都没有交集，不能凭高余弦或行为一致率声称获得了忠实解释。
