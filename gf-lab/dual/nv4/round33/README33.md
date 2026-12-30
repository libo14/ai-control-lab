# 第 33 轮 · Inkling-2-Mini

直接打开 report33.html 交互报告和 probe33.html 历史读出报告。DSH 自带 Python 运行 python dsh33.py 64 可读取第 64 号题，不带参数时提供本机离线回放。实验共 32 张新图 × 4 题 × 6 条件。

01–03 统计在根目录，04–24 位于 results。精简包不包含新题原始激活或训练检查点。云端完整归档 /mnt/workspace/A10-R33-full.zip 包含 195611479 字节，SHA-256 为 00771d9f10c92c18afe86b675035f9340d6d3690a88686f6db831b309e5392f1。工作区 /mnt/workspace/A10Round33/results 内含 24 份分批激活，x 为 32 × 48 × 2304，a 为候选分数，s 为探针输出。av0.pt、av1.pt、ar.pt 分别保存 GRU、激活适配和 LoRA、重建器与优化器状态。probe.npz 和 results/fusion.npz 保存读出和融合参数。

复算依次运行 review.py、intervals.py、report.py。完整包可用 verify33.py 校验解压，paired.py 做分组重采样。Round33.ipynb 依赖魔搭工作区上轮目录 AMD32 中的 bench.json、stable 下 84 个原始激活文件和 sae17.pt。已有采集会跳过，语言模型适配阶段将重训。实际运行通过分阶段上传及 resume.py 完成。

A10 使用 BF16，历史 AMD 使用 FP32。不同批宽的基线会波动。动态退出仅模拟，解释使用合成词表，图可达性仅检验近迁移。风险融合在 AB 的前 16 张图拟合，后 16 张图评估。没有实测在线对话延迟。
