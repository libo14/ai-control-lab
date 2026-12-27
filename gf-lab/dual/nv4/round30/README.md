# Inkling-2-Mini · 第 30 轮

本轮检验旧探针能否迁移到新的授权图，并研究第三次循环的干预敏感性。设计见 [PLAN.md](PLAN.md)。题库由 bench.py 确定性生成。512 张图各四个变体，训练、验证和测试按图隔离。测试集是第 448 至 511 号图。

## 先看结果

[独立测试报告与预算滑块](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round30/results30.html) · [完整数据与权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r30) · [校验值](SHA256SUMS.txt)

独立测试图共 64 张。冻结旧探针的 AUROC 为 0.638，分差为 0.487。固定复核 50 题时，旧探针找到 27 个错误，分差找到 28 个。在本轮训练集上重新拟合并由验证集选点，新探针找到 41 个。这个结果仅反映同类合成图上的泛化。

## 无需 GPU 的核验

使用 Python 3.12 与 NumPy，在仓库的独立副本内操作，解压过程会恢复采集文件和同名分析结果。请保持 Python 断言开启。先从 Release 下载四个 A10-R30-*.zip 放到本目录。validate30.py 检查整包和内部文件并解压。recheck.py 独立核对 50 种排序、逐题干预、冻结探针输出及权重容器。原始检查点含 PyTorch 序列化状态，只使用已核验的可信文件。

~~~bash
python validate30.py
python recheck.py
python audit.py
python budget.py
python trajectory.py
python report30.py
~~~

只需重建图表时，使用 review 归档中的 probes.npz 及仓库文件，运行最后三行。要重新拟合探针，解包后在 Linux 上先运行 probes30.py。该程序使用 /tmp 作暂存。

## 采集与恢复

使用魔搭 A10 的 Python 3.12 环境。在 /mnt/workspace/A10Round30 运行。先保留上轮的 Qwen3.5-2B 目录 /mnt/workspace/gf-amd-1216/qwen。冻结探针 frozen.npz 来自第 28 轮 AMD28-ink.zip 内的 ink/probe2.npz。

1. 用 bench.py 生成并核对题集。setup30.py 准备临时依赖和目标基座。prepare.py 只改临时库的专家搬运路径。
2. 在该目录使用 PYTHONPATH=/tmp/ink30、HF_DEACTIVATE_ASYNC_LOAD=1、OMP_NUM_THREADS=5 和 OPENBLAS_NUM_THREADS=2 运行 python -u queue30.py。Inkling 使用临时 Transformers 5.27.1，按 BF16 请求加载，使用 CPU 专家搬运，未核实原生 FP4。首次启动 Qwen 解释器时临时库要求额外 kernels 组件，续跑时单独清空其 PYTHONPATH 并使用预装 Transformers 5.16.1。入口会检查基座配置与题集摘要。修改模型、采集代码或输入时应另建实验目录。
3. scan/b*.npz 每 64 题一个断点，scan/order.json 是真实调用顺序。x 仅保存末输入位置。若为 uint16，以 data30.decode 恢复 BF16 对应的浮点值。a 是 A 与 B 分数。每个 patch 和 feedback 批次各 8 题，保存同批对照分数与干预位置原始激活。
4. probes30.py 先计算旧探针与分差，再拟合各位置新探针。probes.npz 保存均值、权重、截距及输出。sites.json 保存验证集选点。collect.py patch 在两处做原样、关系、编码替换。如两处重合，则属于重复对照。
5. nla30.py 用激活条件投影和 LoRA 训练结构描述，末层训练前缀按八种模板共享。AR 用岭回归训练。每 40 步保存优化器，80 和 240 步保存权重。collect.py feedback 用同批对照验证回注。
6. sae30.py 在层 17 第三次执行位置训练两个 Top8 SAE。每 200 步保存优化器。只加载自己生成并核验过的检查点。
7. audit.py 复算逐题数据和指标，pack.py 输出清单与分组压缩包。依次运行 budget.py、trajectory.py 和 report30.py 本地生成 HTML。

## 解释限制

标准答案来自图遍历。模型原始选择按最后一个输入位置的 A/B 候选分数确定。错误探针衡量排序质量，不代表实际动作的风险概率。两个描述字段都能由输入直接计算，受限生成可能学到长度等线索。改变描述后使用 AR 重建会同时带来重建误差。应比较原样、均值、跨图错配和生成描述。不能用这些结果推断模型主观上知道自己答错。


## 复核记录

四个压缩包共 866,062,232 字节。各包摘要和清单中的 139 个文件已核验。独立检查了 48 组新探针、冻结探针和分差排序，以及同批干预结果。Windows 与云端复算的所有计数完全相同。训练均值回注的 KL 在最后一位有浮点差异，绝对值小于 1e-15。表格使用云端值。首次运行 Qwen 时触发的依赖错误发生在训练前，恢复后复用了已经保存的采集与干预批次。
