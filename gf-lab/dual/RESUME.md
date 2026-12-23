# AMD 双模型恢复记录 · 2026-12-16

最后成功阶段为双模型 AV/AR 训练完成、独立进程重载通过。实例由用户手动管理。恢复时先检查现有文件，不需要重训或重新下载两个源大模型。

## 云端恢复

在魔搭 AMD WebIDE 终端执行以下命令。旧工作区仍在时使用原目录。

    cd /mnt/workspace/gf-amd-1216
    ls -lh dual21/*.safetensors resume/{main,q4}_full.npy qwen/config.json
    python ../reload.py main
    python ../reload.py q4

如果目录或脚本缺失，将本地 AMD-Dual21-Resume.zip 上传至 /mnt/workspace，使用新目录恢复，避免覆盖原文件。

    cd /mnt/workspace
    mkdir -p restored-dual21
    cd restored-dual21
    python -m zipfile -e ../AMD-Dual21-Resume.zip .
    python check.py
    test -e qwen || ln -s /mnt/workspace/gf-p1/qwen qwen
    test -f qwen/config.json && python reload.py main && python reload.py q4

运行依赖为 AMD ROCm 版 PyTorch、transformers、safetensors、numpy。先执行 python -c "import torch,transformers;print(torch.version.hip,torch.cuda.is_available(),transformers.__version__)"。qwen 是 Qwen/Qwen3.5-2B 的本地目录，基础模型未包含在本压缩包中。若云盘也已清空，需从魔搭恢复该基础模型到 qwen。保留原有环境，先复验后调整版本。

## 实际状态

- main 为 Inkling-2-Mini-Base 第 12 层最后一次循环的输入，2304 维。q4 为 Qwen4-35B-A3B 第 20 层输入，8192 维。源激活按权限成对重复，训练只取 [::2,-1]。200 份合成草稿按模板划分 120/40/40。
- 两个 AV 均为独立投影和 Qwen3.5-2B 最后一层 Q、V 的秩 8 LoRA。AR 是用描述平均嵌入拟合的岭回归。没有修改两套源模型本体。四个 safetensors 是训练完成后的推理权重，未保存优化器、运行进程或 GPU 内存。
- 两个 reload 各复现 200/200，重建 FVU 分别 0.9393351078、0.9942917228。用途命中 31/40、33/40，完整描述仅 2/40、6/40。不能据此自动授权。当前为监督式小基准，原论文完整训练和目标模型新增公开题对仍未完成。
- 如需新激活，用 python reload.py main new.npy 或 python reload.py q4 new.npy。new.npy 为二维浮点矩阵，每行一份相同读点的激活。不要把普通三维数组直接传入，当前脚本对三维输入会隔行取样。
- 本地 DSH 在 Ubuntu /root/.local/bin/dsh，需将 /root/.local/bin 放在 PATH 前。独立 DSH_HOME 为 /tmp/gf-dual-21，临时目录可能被清理。补丁 dual.yml 已验证路由。start.sh 联调曾收到 HTTP 500，node-llama-cpp 尚未确认可加载。先检查依赖和 DSH 传入的用户消息格式，再测试四个问题，检查是否错误走入通用生成。不要读取原有凭据。mini.gguf 为本地 Qwen2.5-0.5B 备用模型，在本机 dual 目录，未包含在包内。此路径不代表云端大模型实时对话。未做公网反代。
- 本机 gf-lab/dual 保存原始归档、脚本和模型。上一轮报告在 ../bench/AMD-Bench.html，研究主线在 ../RESEARCH-GOALS.md。恢复后先核对剩余额度和 AMD 实例，再继续 DSH 与独立 benchmark。不要自动停机。
