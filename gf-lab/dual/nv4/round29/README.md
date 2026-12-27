# A10 第 29 轮

[实验报告](results29.html) · [13 项计划](PLAN.md) · [权重及检查点摘要](files29.json)

## 从 GitHub 复算
在仓库根目录运行以下命令。已安装 Python 和 NumPy 时，复核新题只需另取两个压缩包。下载后先对照 [SHA256SUMS.txt](SHA256SUMS.txt) 校验，保留 ZIP 文件。第 28 轮公开包中已隐去硬件日志的设备标识。完整训练状态另从 [Release](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r29) 获取。

~~~bash
cd gf-lab/dual/nv4/round29
curl -fL https://github.com/libo14/ai-control-lab/releases/download/inkling-r29/AMD28-ink.zip -o ../round28/AMD28-ink.zip
curl -fL https://github.com/libo14/ai-control-lab/releases/download/inkling-r29/A10-029-ink.zip -o A10-029-ink.zip
~~~

按文末顺序运行前三条 Python 命令即可复算数据。最后一条会重新生成本地版 HTML，其可用下载项取决于已下载的归档。

## 保存位置

魔搭工作目录为 /mnt/workspace/A10Round29/。完整包 /mnt/workspace/A10-029-full.zip 在云端按清单回读，705,566,360 字节，SHA-256 为 65c2bfe4923313b6c780165a1eba77306770590e4683c78fd149bec71e822561。包含 8 组解释器的 80 与 240 步权重、优化器检查点、AR 和 4 套 SAE。基座临时下载到 /tmp/ink2。原始目标激活在相邻的 round28 归档中。

## 复算 Inkling 与 Qwen4 的解释评分

先完成上面的新题复核，再在 round29 目录运行下列命令。额外需要 Qwen4 激活及三份 A10 归档。建议在干净的仓库副本中运行，脚本会写入解包目录、同名评分文件和本地版报告。校验时请保持 Python 断言开启。

~~~bash
base=https://github.com/libo14/ai-control-lab/releases/download/inkling-r29
curl -fL "$base/AMD28-q4.zip" -o ../round28/AMD28-q4.zip
for k in recovered scores features; do
  curl -fL "$base/A10-029-$k.zip" -o "A10-029-$k.zip"
done
python recovered.py
python verify29.py scores 5c894f08d78d7a61d38fd63694db4cc122673987c140c0e0b0c75850a8e02385 features 25ef4f5c43399bddb45f0ed6403d781f1e364fa8ba3b311c4515dcb61bef62f1
python evaluate29.py
python report29.py
~~~

在独立目录用上述归档复算后，ink_results.json 和 q4_results.json 的内容均与提交版本一致。若只检查统计结果，可跳过下面的训练归档。

## 核验训练状态

将 Release 中的 A10-029-full.zip 放在当前目录，再运行下列命令。

~~~text
python full29.py 65c2bfe4923313b6c780165a1eba77306770590e4683c78fd149bec71e822561 23
~~~

命令会检查整包摘要和 84 个文件的大小与摘要。参数 23 仅用于本地保留旧分卷且完整包缺失时的恢复。云端已保存完整包时无需重新训练。AMD 停机前回注原件保存在 A10-029-recovered.zip。请区分其中的 restore_ink 首批和 A10 独立运行目录。

## Inkling 基座复测

恢复时先检查 A10Round29/restore_ink 是否有 spec.json、base、loop 和 feedback 批次。原始脚本 ink29.py 与训练脚本相互独立。按新环境的运行记录核对临时依赖、模型配置和内存分配。以 A10 自身基线做原样回填，AMD 原状态另记为 amd_state。不可将两次硬件采集直接拼接。
 
## 停机后数据与本轮进度

[本地训练归档](https://github.com/libo14/ai-control-lab/releases/download/inkling-r29/A10-029-full.zip) 已于 2026-12-26 回读核验 84 个训练文件，包含 12 个优化器检查点、28 个 safetensors 文件、20 份 NPZ 及 24 份 JSON。额外代码和数据按 ZIP CRC 核验。[整包校验记录](verified29.json) 和 [上轮补测归档](https://github.com/libo14/ai-control-lab/releases/download/inkling-r29/A10-029-recovered.zip) 已保留。

| 任务 | 状态与证据 |
|---|---|
| 01–03 | 已查持久盘。Qwen4 回注 12/12 批，Inkling 原 AMD 回注仅 1/12 批，两模型各有 384 条扩展题。 |
| 04 | 权重下载、配置核对和加载脚本就绪。临时 Transformers 5.27.1 已完成加载，A10 固定批次 96 题及三轮激活均已回读。 |
| 05–09 | 已用 AMD 保存激活在 A10 训练 8 组 AV/AR，核对 16 份评分、自由文本、受限解码和重建对照。只评估监督模板。 |
| 10 | 已按模型分别训练宽度 512 和 1024 的 SAE，训练集筛选的单特征仅作关联分析。 |
| 11 | 复算已有 AMD 三轮和旧 A10 末轮干预。新题三次循环及 A10 12 批回注全部完成，三个原样回填对照的分数差为零。 |
| 12 | 已完成 2 × 96 条离线回放，不会触发真实授权。 |
| 13 | 已完成同一批 96 条旧题跨硬件复核。新题也已对齐，A10 答对 61/96，AMD 答对 57/96，8 题改答。 |


## 2026-12-27 · 04、11、13 项完成

[新增原始归档](https://github.com/libo14/ai-control-lab/releases/download/inkling-r29/A10-029-ink.zip) · [逐题结果](cases30.jsonl) · [校验清单](checksums.json) · [复算结果](analysis30.json)

云端保存于 /mnt/workspace/A10Round29/restore_ink/ 及 /mnt/workspace/A10-029-ink.zip。原始归档含 58 个清单文件及清单本身。基线 base、扩展对照 control、循环干预 loop、解释回注 feedback 各有 12 份断点。分别保存固定批次和扩展批次的未干预末位置激活。干预和回注保存候选分数，未保存整段序列。没有更新基座参数或重复训练，第 29 轮训练归档保持原样。恢复本次回注使用第 28 轮解释和 AR 系数。

A10 预装库不含 Inkling。程序实际使用 environment.json 所列的临时依赖和 prepare_ink.py 所示的专家搬运改动。模型按 BF16 请求加载，未确认原生 FP4。首次进程的配置变量被加载报告覆盖，在数据采集前退出。修正后的 runink.py 是实际运行脚本，替代 ink29.py。干预阶段 8 题 × 24 条件超出显存，全部改用 4 题 × 24 条件，两个四题组写成一个文件。固定 8 题的硬件对照与扩展对照有 11 题差异。所有因果效果只与同批未干预行比较。

本地复算需要相邻 round27/Ink27Results.zip、round28/AMD28-ink.zip 和已保存的第 29 轮分析文件。在当前目录运行下列命令。

~~~text
python audit30.py 439a0282286bbe3d0ca781aded747cb5527c88dd3c932fc10de06d41df77fe32
python hardware29.py
python analyze30.py
python report29.py
~~~
