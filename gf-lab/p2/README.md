# AMD 研究交接 · 2026-12-16

从 gf-lab/p2/AMD-Report.html 开始。解压后保留层级，报告可离线切换采集方式与复核政策。原始报告数据在本目录，所有草稿均为合成数据。重建报告可在本目录执行 python -X utf8 verify.py，仅依赖标准库。执行前保留原始证据副本，程序会更新报告、摘要及上级目录的研究包。

## 运行边界

- 本轮不主动暂停实例。魔搭免费实例限官方交互，未启动公网监听、隧道或 DSH 远程调用。实际外发次数为零。任何结果均不构成生产安全保证。
- /mnt/workspace/gf-amd-1216 是持久目录。此前 /mnt/workspace/gf-p1/qwen 为 Qwen3.5-2B 缓存。../Goodfire-ROCm.ipynb 在独立工作目录运行后解压 goodfire-*；本目录的脚本应放在该目录的同一级。不要在含多个 goodfire-* 的目录执行。
- 本地包未附基础模型或完整隐藏状态。重新运行使用新的实验目录。不要把旧的 *.done、*.flag 和 resume/qhash.json 当成新环境的就绪信号。当前机器上不需要再运行 qstage.py。
- 云端 Python 自带 ROCm。用 pip install --no-deps --target 隔离版本，/tmp/gf-hf 对应 versions.txt 的 transformers、tokenizers、safetensors、huggingface_hub；/tmp/gf-sk 对应其余四个包。未替换系统 torch。使用模型仓库自带的 tokenizer-compat，无远程自定义 Python。
- 权重标识见 weights.sha256 与 resume/qhash.json（若已生成）。后者是本机读取摘要，非上游签名。qstage.py 仅适用于资源相同的 Linux 实例，临时文件位于 /dev/shm，约 114 GB 分片驻主存，最长保留约两小时，实例重启会丢失。启动前核算可用内存。该进程不提供网络服务。

## 复算线索

1. extended.py 包括三个固定种子和 100 次计时。parity.json 依次为种子、长度、最大误差、NaN 不符数、阈值翻转数。gate.py 对相同事件做三轮异步模拟复核。qa.py 加载 Control-Lab-01.ipynb 的 Engine，适配 HIP。retry.log 才是补装 sklearn 后的 2B 验收，早期错误日志一并保留。
2. 用官方 modelscope download 下载 thinkingmachines/Inkling-2-Mini-Base 的 JSON、Jinja、TXT、safetensors 到 /tmp/ink。PYTHONPATH=/tmp/gf-hf python recapture.py 运行批量读点，依赖 batch.py 和 main.json。最初 ink.py 按任务标记运行，collect.py 是最后的单条版本，consistency.py 为八例抽查脚本。训练用重启后重采的批量读点；报告逐条主表来自重启前留存的 single_*。
3. PYTHONPATH=/tmp/gf-sk python assess.py 读取 /tmp/main.npy。single.py 与 qass.py 分别读取 /tmp/extra.npy 与 /tmp/q4.npy，需将 goodfire-*/bin/replay 复制到 /tmp/gf-replay。报告中的结果直接核对每一条 decisions 记录。计时戳是单调时钟纳秒，不能跨进程解释为日历时间。
4. qstage.py 完成后在同一实例运行 PYTHONPATH=/tmp/gf-hf python q4.py。模型路径 /tmp/gf-q4。脚本使用第 20 层单个读点。首次完整前向做开关钩子对照。交互模式只处理合成资料且不保存真实问题。训练结果按实际存在的文件验收。
5. python sae.py main、python nla.py main、python free.py main 分别训练稀疏字典、固定说明、生成说明。python semantic.py 取得 2B 语义基线，PYTHONPATH=/tmp/gf-sk python rawfolds.py main 与 plus.py main 对应同原文的五折补充评测。将 main 换为 q4 可复用 Qwen4 激活。folds.py 只对文本组替换了编号，输入不等价，未用于主结论。
6. Qwen3.5-2B 是监督器骨干，目标模型冻结。自由生成仅用监督初始化与文本岭回归，未实现 Anthropic 的联合强化学习。SAE 训练样本少，不能据此解释具体神经元或声称复刻 OpenAI 生产系统。
