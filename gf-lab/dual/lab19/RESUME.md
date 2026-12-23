# AMD 实验恢复记录 · 2026-12-20

## 数据与目录

- 云端工作目录位于 /mnt/workspace/nla-first-sample-20261210，子目录 lab19 保存本次结果。weights/target 为 Qwen2.5-7B-Instruct。本次下载的官方 AV/AR 在 lab19/av、lab19/ar，配置、分词器和 AR 头来自原目录 weights/av、weights/ar。大文件用独立来源记录 av_source.json、ar_source.json 核验，原模型文件不含在本地检查点内。
- 两套自有实验依赖 /mnt/workspace/gf-amd-1216 的 qwen 和 stage17。运行环境是 AMD ROCm 7.2.3、Transformers 5.15.1、Python 3.12。数据抽取使用 bf16，表征转 float32 保存。
- 基本重载文件包含 stage17/{mini,q4}_pairs.json、_hint.npy、_avfree.safetensors、_ar.safetensors 及 confirm17.py。基座权重与原始问题不附在本包。以前的本地 AMD-17-Resume.zip 可恢复旧实验结构。
- 拆包时保持本包原有目录，不要将不同来源的同名文件合并。自由解码检查点放在 free/。受限组在 1729、1730、1731，辅助组在 aux1729、aux1730、aux1731。辅助奖励程序的 Linux 原名是 aux.py，在本机使用 auxiliary.py。所有新权重保存了推理所需的增量，未保存优化器状态。旧 AV 投影等仍从上轮加载。
- 7B 的对照题使用 cap21.py，最后提示位置、hidden_states[21]。早期试验 cap.py 的层与字符串处理口径不同，不进入汇总结果。对照模型社区适配器仍依赖云端 community-lora 下的旧文件。7B 官方权重和社区权重分开统计。

## 离线复算

在解压后的 lab19 目录执行。依赖 Python 3.11+ 与 NumPy。报告使用 UTF-8。

~~~sh
python -X utf8 audit.py
python -X utf8 bench.py
python -X utf8 review.py
python -X utf8 report.py
~~~

audit.py 从逐题预测重建混淆矩阵并检查 FVE。bench.py 从激活重建概率、文本与联合基线。review.py 在相同复核题数下比较检出数。sae19.py 可选，会重新拟合本机的 7B 小型 SAE。bootstrap 未对事后多重比较作校正。复算依赖上一级目录的 Dual17-mini.zip 和 Dual17-q4.zip，随恢复包提供。

## GPU 重载

在克隆的云端工作目录中使用，避免覆盖原始实测数据。预先核实同版本权重、模型路径、激活来源与解释器匹配。

~~~sh
cd /mnt/workspace/gf-amd-1216
d=/mnt/workspace/nla-first-sample-20261210/lab19
python "$d/fresh.py" mini
python "$d/fresh.py" q4
~~~

fresh.py 以原始 AV 为起点，加载末层 Q/V LoRA、AR 投影和固定文本特征。分别与对应的 276 个留出预测 ID 及 FVU 对比。对新输入的单行解释读出需遵循候选集逻辑。multi.py 和 auxiliary.py 可用 PILOT_SEED 环境变量指定种子，free.py 固定单种子。重跑前新建副本。固定候选从标记 A–D、选择 A–D、保持或改变三维按顺序枚举。

## 官方 7B 推理

在云端工作目录中按顺序执行 preflight.py、official.py av、official.py ar 和 bench.py，脚本路径均为 lab19/ 下。生成器自动跳过已有 gen*.json 文件，切换模型、提示或采样参数后应在干净目录中重跑。优先处理 276 条留出，再处理 600 条训练部分。若中断，请检查分片与日志，无需重复下载已验证的权重。queue.sh 中的临时进程号只适用于首次执行，恢复时不要直接运行。大模型文件如缺失，下载工具依赖旧目录 weights/av、weights/ar 中的 .ranges.json。采集、训练与评估没有暴露公网服务。

