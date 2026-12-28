# 第 31 轮 · Inkling-2-Mini

先打开 report31.html。报告无需联网。云端归档 A10-R31.zip 包含 320 个数据、代码与配置文件及 manifest.json，保留原始路径。校验后解压至 cloud/。Round31-offline.zip 包含测试案例、离线分析和 48 个 CPU 蒸馏读出器。它们与 GPU 训练的 48 个 lens*.pt 不同。

## 复现
本地从本目录执行 Python 脚本，依赖 NumPy 和 Node.js。第 30 轮数据不重复打包，需在相邻 ../round30/ 保留 bench.json、manifest.json、probes.npz 及 scan/。按序运行 restore31.py c36d4cb333adceeec9a19ecb105ad00ad0fe0bea204510711d908c7b9a19cf26、analyze31.py、verify31.py、report31.py。要重建离线页面，先解压 Round31-offline.zip，依次执行 offline31.py、student.py、explore31.py、sensitivity31.py、check31.py。

在魔搭上复跑使用 Round31.ipynb，需要 /mnt/workspace/A10Round30/bench.json 与 scan/ 下的 spec.json、order.json 和 32 个 b*.npz。脚本会安装临时依赖并在必要时重新下载模型，已有结果按文件跳过。修改实验设计请另建输出目录。pack31.py 在全部阶段结束后从 A10Round31 目录单独执行。

## 数组约定
ix 是全局题号，a 最后一维依次是 A、B 分数。干预条件 0、1 为当批基线与原样回填。layer 文件依 targets 顺序列出关系和编码两臂。component 文件先注意力再 MLP，各自依循环顺序排列关系和编码两臂。head 文件依 heads 列出置零头。x 保存未干预的末词元激活。route 文件保存专家编号、权重与最终汇合输入。lens 检查点保留验证集最优步的投影参数及优化器，raw 与 tuned 文件保存全样本输出。轨迹 trajectories31.npz 的 raw、tuned 是 B 减 A。详细指标见 metrics31.json。
