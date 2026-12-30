# 数据、权重和代码地图

## 第 33 轮 · 32 张新图

[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/report33.html) · [逐层探针](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/probe33.html) · [复现说明](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round33) · [激活与权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r33)

每图 4 题，6 种条件共 768 条记录。配对分析按图重采样。完整包每个激活分片包含 32 题 × 48 位置 × 2304 维。

**第 31 轮**　[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round31/report31.html) · [复现步骤](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round31) · [下载激活和权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r31)。原始包内有 256 个 NPZ、48 个 PT 检查点以及采集代码与配置。文件说明见[数组约定](gf-lab/dual/nv4/round31/README.md#数组约定)。

**[第 27 轮 · 2026-12-25](gf-lab/dual/nv4/round27)**　第 27 轮新增三位编号的 24 对授权图、两种编码、动作词和 JSON。含原始归档、三组冻结错误探针和逐批校验。

新增[第 26 轮数据目录](gf-lab/dual/nv4/round26)。192 份合成关系题按图成对划分，训练 120、验证 24、测试 48。轻量包在仓库内，优化器和训练权重见 [Release](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r26)。以下目录为早期数据。

[首页](README.md) · [复算课](GUIDE.md) · [文件大小与 SHA-256](results/files.json) · [v1 发布说明](ARTIFACTS.md)

## 按研究问题找材料

| 想研究什么 | 文件与入口 |
|---|---|
| 暂存、复核、拒绝如何影响收件端 | [最小模拟](ai-control-pilot) · [四格夹具](gf-lab/four_cells_smoke.jsonl) · [控制实验台](gf-lab/control) · [草稿决策](gf-lab/p2/decisions.jsonl) |
| 事件与设备移植 | [CUDA 笔记本](gf-lab/Goodfire-GPU.ipynb) · [ROCm 笔记本](gf-lab/Goodfire-ROCm.ipynb) · [补丁](gf-lab/amd/rocm.patch) · [Rust 回放](gf-lab/amd/monitor/examples/replay.rs) · [上游提交与边界](gf-lab/plan.md) |
| 早期 2B 试验及基准 | [A10](gf-lab/p1) · [基准报告](gf-lab/bench/AMD-Bench.html) · [配对记录](gf-lab/bench/paired.json) · [来源与版本](gf-lab/bench/manifest.json) |
| 双模型草稿与改答实验 | [草稿权重](gf-lab/dual/dual21) · [按模型区分的激活、文本、AV/AR、训练和重载脚本](gf-lab/dual/restored17/stage17) · [SAE](gf-lab/dual/sae17.py) |
| 三种子与自由生成 | [训练目录](gf-lab/dual/lab19) · [恢复说明](gf-lab/dual/lab19/RESUME.md) · [消融结果](gf-lab/dual/lab19/audit.json) · [全词表检查点](gf-lab/dual/lab19/free) |
| 7B 参考权重 | [AV 文件哈希](gf-lab/dual/lab19/av_source.json) · [AR 文件哈希](gf-lab/dual/lab19/ar_source.json) · [推理](gf-lab/dual/nv4/run.py) · [生成解释](gf-lab/dual/nv4/texts600.json) |
| A10 对话及安全测试 | [对话与环境脚本](gf-lab/dual/nv4/ink) · [批量原始文件](gf-lab/dual/nv4/batch23) · [审批输入](gf-lab/dual/nv4/batch23/cases.json) · [逐题输出](gf-lab/dual/nv4/batch23/rows.json) |
| 本地 DSH | [配置](gf-lab/dual/dual.yml) · [本地桥接](gf-lab/dual/bridge.mjs) · [回放样本](gf-lab/dual/dialog17.json) · [使用说明](gf-lab/dual/RESUME17.md) |

## 先核对模型与行顺序

- 草稿组 main 是 Inkling-2-Mini-Base，mini 是后训练版 Inkling-2-Mini，q4 是 Qwen4-35B-A3B。草稿实验与 Answer Hints 不能交换同名权重。前者的 400 行含重复权限条件，详见 [v1 说明](ARTIFACTS.md)。
- 双模型短提示实验的 876 个题号对应 874 个不同题面。前 600 题拟合，后 276 题留出。mini_hint.npy 为 876 × 2304，q4_hint.npy 为 876 × 8192。第 12 层第三轮与第 20 层均取最后提示位置的层前向量。Dual17 两个 ZIP 为公开精简包，保留复算数据，移除重复脚本和过程日志，包哈希会与旧报告不同。
- 监督训练用 Qwen3.5-2B 辅助模型，末层 Q/V 秩 8 LoRA 配合激活投影。*_avfree.safetensors 与 *_ar.safetensors 成对读取。lab19 下 1729、1730、1731 为受限 32 句实验，aux 前缀额外使用语义监督。free 为全词表生成，mini64 和 q464 保存第 64 步增量。保存推理参数不保证恢复优化器。
- Qwen2.5-7B-Instruct 采用第 20 层输出 hidden_states[21]，维度 3584。nv4 中 0 后缀是前 600 条，600 后缀是后 276 条。AR 加载缺少 norm.weight，运行代码跳过该层。结果只描述这个实现。
- batch23 中 hint000 至 hint272 及 safe000 至 safe056 共 43 个 NPZ。最后一批提示只有 4 对。数组 a、y、l 依次存激活、四选项归一化概率、输入长度。new.npy 按提示组在前、审批组在后排列，取每对第二条最后一次循环。sft 和 grpo 的 JSON 为描述，NPY 为重建。amd.npy 和 amd.json 是旧参考。逐题 probe 字段为岭回归分数，不能当校准后的概率使用。

## 复算与重新采集的区别

CPU 复算只需要随仓库提供的文件。GPU 目录保留研究时的脚本与运行记录，部分脚本共享变量、使用魔搭绝对路径或依赖先前会话。运行前请读代码，用空白输出目录。历史 HTML 内已标注部分仅保存在原实验环境的引用。

1. 在有 PyTorch、ModelScope、Accelerate 的独立 Linux 环境准备 [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)。A10 实验用临时 Transformers 5.27.1，专家分布在主机与 GPU。ink/replay.sh 会安装临时依赖、改动临时库并可能下载模型，需要足够主机内存。仅测过短对话，不保证每台 24 GB 设备都能运行。
2. 采集脚本依赖原 [Answer Hints](https://huggingface.co/datasets/marco-bazzani/answer-hints) 及整理后的 balanced.json。先核对题号、种子和模板。capture.py 在模型与分词器初始化后运行，safety.py 复用其函数。av.py 依赖另行准备的 Qwen3.5-2B、stage17 和 lab19 目录。原目录布局见恢复记录。
3. 7B 需独立下载 [AV](https://huggingface.co/kitft/nla-qwen2.5-7b-L20-av) 和 [AR](https://huggingface.co/kitft/nla-qwen2.5-7b-L20-ar) 的权重、配置和分词器。对照 [NLA 参考实现](https://github.com/kitft/natural_language_autoencoders) 和[论文](https://transformer-circuits.pub/2026/nla/index.html)核对。分段下载脚本依赖原有元数据，不是通用安装器。
4. DSH 使用本地回环端口，普通对话走独立的小型 GGUF。目标模型问答仅回放。请核对 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) 与运行时版本再安装。

## 发布范围

这里保留实验派生数据、教学材料、方法、脚本、权重增量和必要日志。未镜像第三方完整模型、原始题库、外部源码包、编译工具链、缓存、个人环境、认证资料与冗余恢复包。教学短片提供成片、字幕和制作脚本，不含语音模型。上游条款分别适用，未额外授予第三方资产使用权。激活可能保留输入语义，请勿将含真实客户数据的运行记录直接公开。
