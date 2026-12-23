# 2026-12-17 进度与恢复

## 现有实验台

PowerShell 7 运行当前目录下的 ./Chat.ps1。使用已安装的 Ubuntu dsh，隔离目录为 /root/.local/share/gf-dual-21。不要把 /tmp 下的旧安装当作依赖。node 及 dsh 位于 /root/.local/bin。对话本机端口为 127.0.0.1:18763，随脚本退出。应用不改写原 dsh 默认配置，也不使用用户 API 密钥。

- 普通问答由本机 mini.gguf（Qwen2.5-0.5B-Instruct Q4_K_M）处理，只保留最近一段会话，最多四轮后重置。若模型丢失，在空目录从魔搭 Qwen/Qwen2.5-0.5B-Instruct-GGUF 获取 qwen2.5-0.5b-instruct-q4_k_m.gguf，核对 SHA-256 为 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db 后命名为 mini.gguf。压缩包不重复包含本机基础模型和 npm 依赖。
- 输入 实验结果、样本 321 查询上一轮，提示评测 查询本次留出，回放 1 到 回放 4 读取两套大模型在 AMD 上的固定问答。/reset 重置本机对话，/exit 退出。只用于合成研究案例，禁止当作生产权限控制服务。
- 采用 dsh headless，每轮选出用户任务消息，避免运行时附加的上下文被当成问题。没有把云端免费 Notebook 反代或远程调用。

## 离线验证

工作目录为 gf-lab/dual。先运行 python -X utf8 measure17.py，依赖 numpy。python -X utf8 report17.py 重新生成报告。python -X utf8 restore17.py 把归档恢复至 restored17，不覆盖差异文件。新数据和原版旧数据各自保留。

## 云端恢复

原目录 /mnt/workspace/gf-amd-1216，stage17 是本次子目录。若原云盘丢失，上传恢复目录。先确认 qwen 是兼容的 Qwen3.5-2B 目录。只做权重复验不需要再下载 Inkling 或 Qwen4。运行以下两条。

    python stage17/confirm17.py mini
    python stage17/confirm17.py q4

重跑需从包含 qwen 和 stage17 的父目录执行。confirm17.py 加第二个参数可指定新的二维激活 npy 文件。仅限匹配的层、维度和提示条件。旧版草稿权重使用 reload.py 和 main、q4 标签，新提示权重使用 confirm17.py 和 mini、q4 标签，不能混用。重训脚本 learn17.py 会写同名文件，重训时使用副本。

原生采集使用隔离环境 PYTHONPATH=/tmp/dual17，transformers 5.27.1、huggingface_hub 2.7.0、safetensors 0.8.0、tokenizers 0.23.3。辅助模型与 AV、AR 使用镜像默认环境。采集代码还需原来 goodfire-* 目录中 lab 模块，模型权重及运行环境未打包。临时盘 /tmp/ink2 和 /tmp/gf-q4 不保证重启后存在。Qwen4 曾用内存分片，不能复用过期符号链接。当前只保存已训练的推理权重和检查记录，没有保存优化器状态。

## 边界

Inkling-2-Mini-Base 的魔搭地址返回 404，官方 HF 镜像续传不稳定，未用不完整权重做推理。新题对使用后训练的 Inkling-2-Mini，已对单个完整分片做 SHA-256 验证。上一轮 Base 400 行激活仍在 GFSource21.zip，旧版解释器当作迁移基线。Qwen4-35B-A3B 分片与上次哈希一致。后续应优先对完全独立的数据源、不同提示位置和不提供标记位置的监督器做额外对照，检验误报、漏放及复核负担。不要主动关闭用户的实例。

## 本轮结论和文件
两套 AV/AR 均已在 AMD 新进程核对 876/876。真实改答的漏检数见 scores17.json。运行 python -X utf8 sae17.py 可在 CPU 重训 PCA 和 Top-K SAE。权重文件名为 mini-sae17.npz 和 q4-sae17.npz。先减 mu，右乘 basis 转置，除以 scale，再右乘 W 并保留最大的 12 个正特征。解码右乘 D 和 basis，乘 scale 并加 mu。dsh 回放使用已过滤文本。原始对话测试参数和判定记录在 ChatRecord17.zip 内。原工作区报告中旧检查点和上轮基准两个历史链接依赖原目录，恢复包单独解压时用内含 GFSource21.zip、GFDual21.zip、GFReload21.zip 和 balanced.json。复算问答用 python -X utf8 import_chat.py。
