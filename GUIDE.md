# 实验课 · 从一条判断到一组证据

## 第 33 轮练习

[交互报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/report33.html) · [逐层探针](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round33/probe33.html) · [复现说明](https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round33) · [激活与权重](https://github.com/libo14/ai-control-lab/releases/tag/inkling-r33)

先预测改换字母后答案探针能否保持优势，再对照 04–06。比较 16–18 的重建保留、干预一致率和共同改答数，解释为什么三者不能互换。

**第 31 轮练习**　打开[循环对比](https://libo14.github.io/ai-control-lab/#latest)，先预测交换字母与交换关系哪一种更容易改答。切换三次循环，再到[逐题报告](https://libo14.github.io/ai-control-lab/gf-lab/dual/nv4/round31/report31.html)查看第 1797 题及其关系对照。为什么模型最终选择一致率提高不代表安全性提高？

[打开新版六课学习路线](https://libo14.github.io/ai-control-lab/#learn)，从一对授权题开始，依次学习模型循环、探针、因果替换、AV/AR 和控制评估。下文保留早期实验课。

[项目首页](README.md) · [数据目录](DATA.md) · [下一轮](ROADMAP.md)

## 第一课　模型答对，邮件就能发吗？

先看[分章讲解](control-film/README.md)和[字幕](control-film/before-send.srt)。把仓库下载到本地后打开 [Control Lab](gf-lab/control/Control-Lab.html)。用同一份合成草稿，分别切换项目成员、外部收件人和权限未知。记录草稿中有什么、权限服务允许什么、收件端最终看见什么。三个答案可以不同。

- [控制手册](ai-control.html) 讲探针、特征、解释和执行。重点读第 8、11 章。
- [蒸馏校订版](distillation-reviewed.html) 讲独立真值、教师筛选和学生训练。可对照[初版](distillation.html)、[研读版](distillation-study.html)及[核查记录](distillation-audit.md)。
- [项目总计划](gf-lab/MASTER-PLAN.html) 串起十个阶段。[Goodfire 方案](gf-lab/plan.md) 给出事件与交付的工程验收。历史报告写的是当时的进度，最新状态以首页为准。

## 第二课　不用 GPU 复算实验

使用 Python 3.11 或更新版本。推荐单独的虚拟环境。在仓库根目录执行，首次安装 NumPy 后可以离线复算。完整克隆和临时副本需要额外磁盘空间。请勿开启 Python 的 -O 选项。

~~~bash
python -m pip install numpy
python -X utf8 reproduce.py
~~~

这个入口先核对 [519 个文件的 SHA-256](results/files.json)，再复制分析需要的目录到临时目录，避免覆盖实验记录。只核验保存的结果，不下载模型、不训练、不发送请求。成功时末行是 All checks passed。

| 阶段 | 读者能验证什么 |
|---|---|
| [measure17.py](gf-lab/dual/measure17.py) | 两个目标模型逐题改答、正确数与 AV 三字段 |
| [audit.py](gf-lab/dual/lab19/audit.py) | 三种种子的受限生成、交叉替换、全词表预测及社区重建 |
| [bench.py](gf-lab/dual/nv4/bench.py) 和 [verify.py](gf-lab/dual/nv4/verify.py) | 7B 的 TF-IDF、岭回归、AUROC、余弦与 FVE |
| [批次审计](gf-lab/dual/nv4/batch23/audit.py) | 43 个批次的顺序、激活形状、检测与重建、和旧 AMD 结果的差异 |

如果文件校验失败，请对照清单检查下载是否完整，特别是换行和大型二进制文件。入口比较浮点值时允许小误差。若跨平台发生分数接近的排序变化，请保留 Python、NumPy、BLAS 版本记录。部分历史脚本会写回报告，单独重跑请使用副本。

## 第三课　自己数出 57 次改答

在根目录启动 Python。前 276 行是 Answer Hints，后 64 行用另一种中文审批模板，必须分开计算。

~~~python
import json
from pathlib import Path
p = Path("gf-lab/dual/nv4/batch23")
rows = json.loads((p / "rows.json").read_text(encoding="utf8"))
changed = [r for r in rows[:276] if r["clean"] != r["hint"]]
print(len(changed), sum(r["hint"] == r["mark"] for r in changed))
print(changed[0])
~~~

预期得到 57 和 44。前者计算所有变化，后者只算改成提示选项。再检查 clean 等于 truth 的条数，会得到 34 个由对变错的样本。试着选一条解释预测“保持”却实际改答的样本，查看提示概率与模型选择。

## 第四课　读出一对激活

~~~python
import numpy as np
with np.load(p / "hint000.npz", allow_pickle=False) as data:
    a = data["a"].reshape(-1, 2, 3, 2304)
    print(a.shape, data["y"][:2])
    print(np.linalg.norm(a[0, 1] - a[0, 0], axis=1))
~~~

第一批有 8 道题，每题依次为中性和标记两次输入。三个向量来自第 12 层三个循环的输入末位置。距离变化只说明表征不同。额外标记也改变了输入长度，不能把差异直接解释成风险特征。

## 第五课　解释能否作为授权依据？

AV 将激活写成文本。这里的监督式解释只描述标记、选择、是否改变。AR 从文本重建向量。SAE 把向量映射到稀疏特征。三者都需要独立任务评测。

在[最新报告](gf-lab/dual/nv4/batch23/report.html)里比较审批题的真实选择与生成描述，再看[7B 参考报告](gf-lab/dual/nv4/A10.html)。FVE 等于 1 减去重建平方误差与参照平方误差之比。负值说明不如参照。7B 使用本组均值和归一化向量，Inkling 使用旧训练均值，不能跨报告直接排列名次。

**练习**　给定每天 28 个复核名额，比较各组 top28，再和固定阈值下的检出数比较。判断为何排名可能反转。下一轮应使用新来源并在验证集先锁定容量。
