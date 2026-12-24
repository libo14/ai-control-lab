# Round 25 · SAE、蒸馏与交付回放

> 本目录包含实测摘要、原始配对干预批次、脚本与报告。原始压缩包、部分派生参数和外部运行时未随目录发布，以下完整复算说明对应原工作区。

打开 report.html 阅读完整结果。编号沿用对话第四至六项。两份魔搭原始包已下载到本目录。没有真实收件人、外部发送或生产服务。

## 本地复算
从本目录运行 Python 3.11 和 NumPy，保留相对路径。先运行 python -X utf8 verify25.py 校验归档、学生参数与收件记录。若需要重算，按以下顺序运行。

1. python analyze25.py 使用 ../round24/bench.json 与 48 个 case*.npz。
2. python sae25.py 使用 ../../restored17 的 main.json、resume/main_full.npy、stage17/ood17.json、stage17/mini_ood.npy。sae251.npz 至 sae253.npz 为三组离线字典和探针输出。实时干预独立使用 dictionary.npz。
3. python distill25.py 和 python distill25.py --qwen 分别使用同目录下 resume/q4_full.npy、stage17/q4_ood.npy 与本轮 qwen.json。students.npz 和 text_students.npz 各含 8 配置 × 3 个种子的权重、词表和样本索引。D 依据为训练数据提取的提示词，F 两种教学预算在报告中注明。
4. python delivery25.py 需要 ../../../amd/inference/src、../../../amd/lab.py 和已有 Windows Rust 实验程序 ../../../amd/bin/replay.exe。使用固定 10% 复核预算。复算耗时数值会变动。硬规则独立验证在 registered.json。模拟收件箱逐条记录在 receipts25.json。
5. python verify25.py 然后 python report25.py。Windows 建议加 -X utf8。rocm.json 提取自 ../../../AMD-1216.zip 的 parity.json，对应旧 AMD 设备实验。

## 魔搭 A10
工作目录 /mnt/workspace/nla-first-sample-20261210/nv4/ink/round25，使用上一轮已有模型、临时库 /tmp/ink24、/tmp/ink2、同级 round24 与 /mnt/workspace/gf-amd-1216 的持久化资源。先用 PYTHONPATH=/tmp/ink24 HF_DEACTIVATE_ASYNC_LOAD=1 OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=2 python -u causal25.py。每完成一对条件原子写入一个文件，重启时跳过已有批次。待完成后在预装环境运行 bash after25.sh，再运行 python extended25.py。不能跨数据版本混用已有 case 文件。

云端原始归档 /mnt/workspace/A10-25.zip 与 /mnt/workspace/A10-25checks.zip。前者含 A10 字典、干预概率、草稿评分和 Goodfire 测试，后者含三长度数值对照、基准计时及模拟回放。学生训练与 800 条交付回放在本地完成。Round25.zip 保存本轮文件，复算仍依赖上述历史输入和运行时。
