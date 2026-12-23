# Goodfire 实验包 · AMD ROCm

用于魔搭 Linux x86_64 的离线自检和探针实验。无需开端口，不会拉模型或安装软件。Notebook 选择已装 ROCm 的 Python 内核，运行全部即可。完整 ZIP 可独立解压后在根目录运行 python lab.py。仅使用可信来源的包，其中含本地编译的程序。

## 环境与结果

- 建议 Python 3.10+、平台匹配的 ROCm PyTorch、Triton 3.6 或兼容版本、safetensors >=0.4。上游声明 torch >=2.11。CPU 自检使用 2.8.0+cpu，不能据此推定旧版 GPU 支持。勿用 pip 覆盖平台的 torch 或 triton。ROCm 也使用 torch.cuda 接口。
- 看 report.json 的 hip、arch、protocol、gpu.parity。只有 HIP 非空、协议通过且 GPU parity 为 PASS 才算 AMD 自检通过。若失败保留报告和错误堆栈。参考函数仅覆盖单段输入。p50/p95 为预热 10 次后的 100 次设备计时，输入为合成张量，不含模型生成与 Rust 进程。
- 本地只做了 CPU 解释器数值测试和目标架构离线编译，未实测 AMD 性能、Linux 二进制运行或真实风险召回率。check_math.py 用 FP64 检查滑窗、尾状态、二阶矩及投影，容差 atol=rtol=1e-4。GF_DEVICE=cuda 时直接跑设备。check_compile.py 使用 GF_ARCH 选择 gfx90a、gfx942、gfx950 等，检查代表性特化，设备仍需 JIT。
- 模型、tokenizer、训练好的探针均另备。Inkling 的实际模块、循环序号、词元对齐和精度要先核验。未移植 NVFP4 模型加载器。不要混用其他模型探针。

## Notebook 接口

```python
# 已有模型，选定一个输入为 [batch,tokens,hidden] 的模块。仅单条无填充样本。
with torch.inference_mode(), lab.tap(module, position=slice(None)) as calls:
    model(**inputs)
h = calls[call_index][0]  # 对共享模块明确选择第几次调用。长序列注意显存
ids = inputs["input_ids"][0].to(h.device).contiguous()
cu = torch.tensor([0, len(ids)], device=h.device, dtype=torch.int32)
# 仅使用在相同模型、层、位置及预处理下训练的可信 meanmax checkpoint
probe = gf.Probe.from_checkpoint(checkpoint, device=h.device)
scores, state, _ = gf.probe_fwd_prefill(probe, h.contiguous(), ids, cu)
# 演示用固定阈值 0.5，输入必须是有限的逐 token 分数
demo = lab.monitor_scores(scores[:, 0])
```

lab.monitor_scores 生成占位文本 x 的单请求 SSE 并以子进程回放。review 触发阻断，audit 仅记录。Full Hold 在完成前缓存输出。该演示没有接管模型真实响应，不应直接用于生产。真实阈值需用独立留出集校准。

## 改动和复建

- [goodfire-inference 0.6.0](https://github.com/goodfire-ai/goodfire-inference/tree/7d9140a1ffc787af5e59f303437c4ea2d612d9bd) 的差异见 rocm.patch。使用标准 Triton 滑窗、后端自动布局、正数的 exp2/log2 幂运算、IEEE 点积和 torch.addmm。以可移植性及精度为先，性能需与原版在相同环境下测量。
- [goodfire-monitor 0.10.0](https://github.com/goodfire-ai/goodfire-monitor/tree/39ee0af77cfcfe03c55c1c27c19ac5dfdf1a3b9e) 的 Rust 核心保留原版。新增 examples/replay.rs 和离线 cargo 配置。在完整包 monitor 目录执行 cargo test --locked --offline 和 cargo build --release --locked --offline --example replay，复制 target/release/examples/replay 到 bin/（包根目录）。预构建版采用 Rust 1.100.1 的 x86_64-unknown-linux-musl 与 x86_64-pc-windows-gnu 目标。Linux 若挂载点禁止执行，请换到平台允许执行的工作目录。
- 原项目许可见各自 LICENSE。完整包 monitor/deps 包含依赖源代码与许可。Rust 标准库许可见 https://www.rust-lang.org/policies/licenses 。
