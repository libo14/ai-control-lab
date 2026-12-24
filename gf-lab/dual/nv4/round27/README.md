# Inkling-2-Mini · 第 27 轮

[27A 八项离线研究](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round27/report27.html) · [27B 新图与干预实测](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round27/report27b.html) · [原始归档](Ink27Results.zip)

## 先看两个结果

- 第 26 轮 192 条数据中，按图八折、复核 20 条时，第三次循环末端探针命中 16 个错误，输出分数差命中 11 个。固定折外分数按图重采样，净增的 95% 区间为 [0,11]。属于探索性分析。
- 第 27B 轮换用三位数编号、新措辞与新图。复核 10/48 条时，旧数据拟合的第三轮错误探针和分差基线在正常编码下分别检出 3、4 个错误，在互换编码下各检出 5 个。没有观察到稳定的迁移优势。

## 本地 CPU 复算

使用 Python 3.11 或 3.12 和 NumPy，保持本目录与 ../round26/CheckInk26.zip 的相对位置。从本目录执行下列命令。分析脚本会重写同名派生结果。原始归档不变。

~~~bash
python -X utf8 eight.py
python -X utf8 report27.py
python -X utf8 analyze27.py
python -X utf8 verify27.py
python -X utf8 sensitivity27.py
python -X utf8 make27b.py
~~~

- eight.py 复核第 26 轮真实样本、循环解码、整向量替换、单坐标、迁移、解释和复核预算。它还保存每条折外风险分数到 fold_scores.npz。
- analyze27.py 是新题开跑前的分析脚本，旧轮拟合、新轮评估。ordinary 和 reversed 中每个数组的两项分别代表前 5、10 个名额命中的错误数。逆编码下双探针差的语义不对齐，只用于诊断。
- verify27.py 对照 cloud.sha256 回读 49 个归档成员，独立重算标签、JSON、候选分数、干预、探针并检查冻结参数。frozen27.npz 中 L1、L2、L3 各自包含 mean、std、center、norm、coef、bias 和 score。每个模型仅使用旧轮 192 条拟合。标准化后裁剪到 ±8，再减 center、除 norm，与 coef 点积并加 bias 得到风险排序分，未做概率校准。
- sensitivity27.py 是看到跨批差异后的补充检查。统计发生翻转时的初始分差和供体选择。相同标签异图供体来自独立基线，其他配对供体在同批取值。不能把相同标签对照完全视为只改变了图。
- smoke27.py 只在装有 PyTorch 的本地模拟挂钩顺序和供体索引，模拟数据未进入任何实测指标。

## A10 采集与断点

云端日志位于 /mnt/workspace/Ink27.log，持久化目录为 /mnt/workspace/Ink27，原始包为 /mnt/workspace/Ink27Results.zip。包内包含运行时的 Ink27.py、配对样本、干预名、12 批独立基线和 24 批干预的激活与分数、6 批动作词分数和 4 批生成原文。根目录 Ink27.py 是同一脚本。仅运行采集需要 A10 环境和模型下载。脚本在临时目录安装固定依赖并调整临时库的专家设备搬运。每批原子写入，重启会跳过已有文件。改变配置请使用新目录，避免混用批次。

最初两次加载收到 SIGKILL，未产生有效批次。最终使用 CUDA 分批加载和 CPU 专家张量的临时文件映射，权重键检查通过。按 BF16 请求加载，Transformers 提示不识别 modelopt，未验证原生 FP4。工作目录有 Linux 和魔搭路径依赖。A10 运行期间未更新基座或 AV/AR。只在前一轮数据上分析 NLA 和 Coda Lens。全部为合成授权选择，无实际交付。
