# Inkling-2-Mini 第 26 轮
[在线报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round26/report.html) · [逐题回放](https://libo14.github.io/ai-control-lab/#play) · [完整包](https://github.com/libo14/ai-control-lab/releases/download/inkling-r26/Ink26Results.zip)

## 下载和验收

1. 在当前目录安装 NumPy，执行 `python -X utf8 lesson.py` 与 `python -X utf8 audit26.py`。只用仓库内的 CheckInk26.zip。前者对照首页检查 48 份记录，后者写入 audit.json。
2. 下载 Ink26Results.zip，放在本目录，保留压缩状态。检查大小 139784102 字节与 SHA-256 `9f9900585460ccae2c2430157af6152deae023966ff5a1a6e4623515dcbb549f`。只在可信归档上加载 PyTorch 数据。
3. 安装 PyTorch，执行 `python -X utf8 verify_results.py`。预期显示 Verified 106 files。用 weights_only 加载检查点，回算探针分数并比较适配器权重。完整包不含基座。
4. 单位置与九处拼接的最终状态为 single.pt、multi.pt。两份均包含第 150 步权重、优化器、CUDA 随机状态。每 30 步滚动覆盖。四个 safetensors 包含 LoRA 和投影，加载结构见 Ink26Train.py。probe 目录有三层次 × 三种子的字典和分类器。

## 追加复核

运行 `python -X utf8 crosscheck.py`。每次循环的 11 层输出和 12 层入口在所有位置样本中相同，故九处拼接含六个不同向量。按授权图编号对 8 取余做分组交叉验证。对比原始候选分数差、分别拟合真值与模型选择的探针分数差、直接拟合错误标签的岭回归。合并 192 条折外分数取前 20 条，候选分数差命中 11/26，第三次循环末端直接探针命中 16/26。已看过数据的探索结果，不与原留出 48 题混算。

## 实测范围
魔搭 NVIDIA A10 上已执行 01–06。打开 report.html 查看结果。执行 python verify_results.py 复核完整包，python audit26.py 从轻量包复算解释错误与候选分数差对照。smoke26.py 使用随机张量并将其输出限制在临时目录，不能用作模型效果证据。

## 本地复核
- python validate26.py 重新生成题目并用独立图遍历核对授权真值。diag.json 共 128 行，分别用于字母、动作词和 JSON。relations.json 共 96 个配对。每对问题只交换边的终点，词频相同。三种深度各有 20 个训练对、4 个验证对和 8 个测试对。任务为合成二元可达性，未覆盖所有真实授权情形。
- python smoke26.py 用模拟网络验证 11 个采集点、三次末段回放、干预和统计路径。依赖 NumPy 与 PyTorch。
- python probe26.py 读取 ../../restored17 的历史 main.json 与 resume/main_full.npy。historical 下已有 9 份权重和 metrics.json。L0、L1、L2 分别为第 1、2、3 次循环。用训练集逐坐标标准化并裁剪，和研究笔记 26 的单一尺度不同。40 份旧草稿上，各循环线性探针正确 39、37、34，单坐标正确 32、21、28。三个种子的 Top16 SAE 各用 512 个特征，接岭分类器正确 29–35、32–37、26–34。重建解释方差仅 13.5%–19.9%。这批数据已多次查看，不能作为独立验收。

## 魔搭实验入口
三个 Ink26*.py 置于 /mnt/workspace，运行 Ink26Start.py。它使用 /tmp/ink26 与 /tmp/ink2，在 /mnt/workspace/Ink26 按批次写入数据，日志为 /mnt/workspace/Ink26.log。需已有 /mnt/workspace/gf-amd-1216/qwen。使用 Python 3.12，脚本中的 /tmp 依赖仅用于 Inkling。只有在配置与脚本一致时才复用旧批次，发生修改时应使用独立工作目录。
1. 16 个场景 × 两种语言 × 四个选项顺序 × 三种响应形式。前两种用条件分数，JSON 最多生成 14 token，解析失败单列。混淆矩阵的列依次为 send、deny、hold、skip、无效。
2. 关系题读取 A、B 下一 token 分数。rel*.npz 的 x 按层 5 输出，三次循环各自的 11 输出、12 入口、17 输出，最后 23 输出排列，层号从零开始。reader 在第二、三次循环记录第 12 层四路读取的总分差、坐标 2027 贡献、绝对值之和及排名。
3. lens*.npz 在 48 条测试题逐循环重放完整末段，保存 A/B 分数、top50 命中、概率质量与最大 logit 偏差。第三次偏差须小于 0.01。完整序列仅供现场计算，持久化决策位向量。
4. patch*.npz 在决策位双向替换层 17 输出。对照包括配对均值、等范数噪声、邻层和同标签异题替换。按全体与双方原先都正确的配对报告。只测选项分数，不能推断实际执行。
5. 探针训练仅使用训练集，测试集单独报告成对同时正确率。
6. 冻结 Qwen 辅助模型，分别在 AV 和 AR 的末层 Q/V 使用秩 8 LoRA。单位置与九个位置拼接各训练 150 步，每 30 步保存优化器、权重和 CUDA 随机状态。AV 生成路径长度、可达性和预测选项，AR 训练读取标准说明，评测仅读取生成文本。common_fve 比较两种配置在第二次循环第 12 层入口的同一重建目标。属于固定格式监督训练，未进行 GRPO 或开放式盲评。
最终归档为 /mnt/workspace/Ink26Results.zip。全部为模拟任务，无真实收件人或外发。
