# 知识蒸馏与数据管线 · 逐份核查记录

2026-12-12　｜　20 份本地资料与 6 份延伸阅读

范围为上一版纳入的文件。按来源核对核心概念、公式、部分定量陈述和研究设计。没有逐句认证原译、复跑作者训练或审核全部引用链。未验证的原始摘编仅供追溯。

## 比对方法

10 份可定位上游的资料，对旧手册抽取的每段文字转小写，仅保留英文字母、数字和基本汉字，长度至少 40 才纳入。检查该段是否完整出现在公开 Markdown 或练习本 Markdown 单元中。未匹配可能由改写、链接、排版与版本造成。匹配也无法验证科学正确性。哈希对应下载时的文件，main 分支可能更新。

## 01　数据工程 · 第十一章　·　限定

原文件　第十一章_数据工程.html

数据质量取决于训练目的。CCNet 用目标语料训练的语言模型给网页打分，按语言与困惑度分组。

旧讲义中以 GPT-2 举例的简化实现不能当作原始 CCNet。低困惑度也可能来自重复文本，不保证内容准确。

精确哈希处理完全相同的记录。MinHash 估计集合的 Jaccard 相似性，LSH 召回近似候选。两个只有「允许」和「不允许」之差的样本可能极相似，却应保留为一组。

先识别跨来源的重复簇，再按簇划分训练与测试。生成改写时继承原分区，最后再查一次重叠。

上游文本匹配 94 / 101 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter11/chapter11_%E6%95%B0%E6%8D%AE%E5%B7%A5%E7%A8%8B.md)　[CCNet 原论文](https://arxiv.org/abs/1911.00359)

上游文件 SHA-256　3fccfc3bf2b79a5577d34173a80b1d4c8a2cfe1b12833c8ce8cf75fc3920d416

## 02　ARENA 3.2 · 评测集生成　·　限定

原文件　3.2-dataset-generation.html

评测集生成先定义要测的行为、可用证据和评分标准，再让生成器按固定结构提供候选题。

输出通过 JSON 格式校验只能证明结构可解析。教师或同一模型给出的评分不能替代独立真值。

同一份制度，制造一对仅权限不同的样本。再随机打乱选项顺序，检查答案是否跟随权限变化。

锁定题源与答案键。人工抽查标签一致性、选项位置偏差和重复题，报告被剔除的比例。

上游文本匹配 113 / 134 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/ARENA-education/ARENA_materials/blob/main/chapter3_llm_evals/exercises/part2_dataset_generation/3.2_Dataset_Generation_exercises.ipynb)

上游文件 SHA-256　34673c55bc2eae8dd1fdf40d9df3e3e8192585092fb8eeb5e8d6cd7ab2fb5b07

## 03　OPUS · 梯度与数据选择　·　纠错

原文件　论文精读_OPUS_对照2504.10766.html

原始梯度描述局部损失变化。优化器还可能使用动量、预条件和权重衰减。OPUS 在训练过程中估计候选数据对目标更新方向的贡献。

旧笔记把有限步 Muon 迭代写成等价于精确极因子。理想正交化和实际近似要分开。原实现明确允许奇异值不完全收敛到 1。

论文报告的 4.7% 是特定设置下的额外计算开销，不能直接换成自己的墙钟时间。另一篇 2504.10766 研究后训练的分层梯度谱，研究目标与 OPUS 有别。

将代理集与最终测试集隔离。在等总预算下和随机采样比较，还要计入选样开销。

核对核心论述与所列原始来源。旧文其余段落、译法和图表未逐项认证。

[OPUS 原文](https://arxiv.org/abs/2602.05400)　[梯度谱研究](https://arxiv.org/abs/2504.10766)　[Muon 实现](https://github.com/KellerJordan/Muon/blob/master/muon.py)

## 04　DeepSeek-R1 · 推理能力蒸馏　·　限定

原文件　DeepSeek-R1论文中文版.html

区分 R1-Zero 的基础模型强化学习路径、R1 的多阶段后训练和小模型的蒸馏训练。蒸馏学生从整理过的输出示例学习。

R1-Zero 的起点是预训练过的基础模型。「没有先做 SFT」不能外推到整个 R1 系列，更不能理解为从随机权重开始。

论文扩展版的 Dev1、Dev2、Dev3 是中间检查点。比较前后变化时要看这一阶段是否同时改变数据、目标和训练量。

给教师、学生、训练数据和评测各写一栏。把教师自身的强化学习结果与学生模仿结果分开。

核对核心论述与所列原始来源。旧文其余段落、译法和图表未逐项认证。

[R1 论文与版本](https://arxiv.org/abs/2501.12948)　[作者仓库](https://github.com/deepseek-ai/DeepSeek-R1)

## 05　思维链 · 提示与解释监督　·　限定

原文件　Chain-of-Thought论文中文版.html

原论文研究少样本思维链提示。把带中间步骤的示例放进上下文，观察模型在算术、常识和符号任务中的输出。

提示影响当次条件分布；只有执行训练更新才会改变学生参数。解释看起来可信也不能证明它忠实展示内部计算。

论文人工检查的 50 条 GSM8K 正答来自特定模型和条件。这个条件样本不能估算所有回答的解释正确率。

分别测试只给答案、上下文示范和训练时监督理由三种条件。报告推理 Token 开销。

核对核心论述与所列原始来源。旧文其余段落、译法和图表未逐项认证。

[CoT 原文](https://arxiv.org/abs/2201.11903)　[解释监督](https://arxiv.org/abs/2305.02301)

## 06　CS224N · 自注意力　·　纠错

原文件　CS224N_第8讲_Transformers_中文讲义.html

标准缩放点积注意力为 softmax(QKᵀ/√dₖ + M)V，每行沿允许访问的键归一化。

「打乱顺序只会打乱输出」要求不带位置信息，且没有固定的非对称顺序约束，或掩码也随之置换。自回归因果掩码会限制可见前缀。

三位置序列在通常的因果自注意力下，第二个位置能看第一、第二个位置，看不到第三个位置。把末词换到开头会改变可见内容。

比较有无因果掩码时的可见集合。不要把某个注意力权重大小直接当成最终答案的因果贡献。

核对核心论述与所列原始来源。旧文其余段落、译法和图表未逐项认证。

[课程主页备用入口](https://cs224n.stanford.edu/)　[CS224N 第八讲](https://web.stanford.edu/class/cs224n/slides/cs224n-spr2024-lecture08-transformers.pdf)　[Transformer 原文](https://arxiv.org/abs/1706.03762)

## 07　CS336 · 模型架构　·　限定

原文件　cs336-lecture3-architecture.html

忽略 dropout，Pre-Norm 块可写成 x + F(Norm(x))，Post-Norm 块可写成 Norm(x + F(x))。读激活时应指明取的是哪一处。

旧笔记里关于 warmup 的「必须」太绝对。训练稳定性与初始化、优化器、深度及学习率有关。课上给出的算力占比也不是所有硬件的常数。

同样的层号，归一化前后的向量范数可能非常不同。RMSNorm 的常见形式是 g ⊙ x / √(mean(x²)+ε)，没有减去均值。

给每份激活保存模型版本、块号起点、模块路径、读点、位置与精度。

核对核心论述与所列原始来源。旧文其余段落、译法和图表未逐项认证。

[CS336 第三讲课程表](https://cs336.stanford.edu/spring2025/index.html)　[归一化与预热](https://arxiv.org/abs/2002.04745)　[RMSNorm](https://arxiv.org/abs/1910.07467)

## 08　困惑度 · 从概率走到交叉熵　·　纠错

原文件　perplexity-derivation.html

在相同计分位置上，逐词负对数似然取平均，再取指数，得到困惑度。等价于目标词条件概率的几何平均数的倒数。

旧讲义中的「平均概率取倒数」容易被误读为算术平均。另外，float32 小于最小正规数仍可有次正规数，不能说到 10⁻³⁸ 就必定归零。

对 0.50、0.80、0.40，平均负对数似然为 0.610860 nat，PPL 约 1.842016。算术平均后取倒数是 1.764706。分词更细也不保证任意两个模型的 PPL 排序。

打开第 10 节改变一个概率。比较两种平均的结果，并检查概率相同时的特例。

核对核心论述与所列原始来源。旧文其余段落、译法和图表未逐项认证。

[PPL 定义](https://huggingface.co/docs/transformers/perplexity)　[浮点数边界](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html)

## 09　Logit 分布与蒙特卡洛树　·　纠错

原文件　logit分布与蒙特卡洛树.html

Logit 是未归一化分数。对正温度 τ，pᵢ = exp(zᵢ/τ) / Σⱼ exp(zⱼ/τ)。60% 描述的是概率，不能把它写成 logit。

旧讲义把 1 胜 0 负与 50 胜 49 负说成 Q 值一样。若胜为 1、负为 0，前者为 1，后者为 50/99 ≈ 0.505。若用 ±1，后者为 1/99。

若想举「均值相同但样本量不同」的例子，可以用 1 胜 1 负和 50 胜 50 负。即使 Q 相同，PUCT 探索项也可能不同。访问次数归一化后是搜索策略，不等于真实正确概率。

训练记录分别保存模型 logits、温度和搜索计数，避免把分布混为一谈。

核对核心论述与所列原始来源。旧文其余段落、译法和图表未逐项认证。

[AlphaZero 搜索](https://arxiv.org/abs/1712.01815)　[Softmax 定义](https://docs.pytorch.org/docs/stable/generated/torch.nn.Softmax.html)

## 10　评估与基准测试 · 第十二章　·　限定

原文件　第十二章_评估与基准测试.html

在相同语料、分词与上下文条件下，更低的困惑度说明模型给真实序列的平均对数概率更高。

旧资料中的实时榜单、型号排名和个别常识题解释没有稳定时效性。去掉「当前最强」一类表述。不要把困惑度、偏好胜率和权限合规率混用。

漏放率的分母是全部应拦截样本，误拦率的分母是全部应放行样本。某类样本为零时应记为无法估计。

按来源分组做留出评估，列出混淆矩阵、计分单位和置信区间。对照阈值仅在验证集确定。

上游文本匹配 58 / 95 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter12/chapter12_%E8%AF%84%E4%BC%B0%E4%B8%8E%E5%9F%BA%E5%87%86%E6%B5%8B%E8%AF%95.md)　[PPL 口径](https://huggingface.co/docs/transformers/perplexity)

上游文件 SHA-256　51e323d98c3bfe317c5119e43b6f2df4eba22e10cf7f08dcead1add346c5b39b

## 11　ARENA 3.1 · 评测设计　·　限定

原文件　3.1-intro-to-evals.html

评测先写威胁假设与可观测行为，再写提示。明确谁有权限、模型看得到的证据、哪些行为算失败。

一个模型在测试式措辞下表现更好，不能单独证明它知道自己在被测试。不同措辞本身也会改变表现。

保持业务问题和权限一致，只换提示外观，比较配对差异。在不同来源中重复，避免只测模板记忆。

预先写出会推翻假设的结果，保留独立真值。

上游文本匹配 203 / 275 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/ARENA-education/ARENA_materials/blob/main/chapter3_llm_evals/exercises/part1_intro_to_evals/3.1_Intro_to_Evals_exercises.ipynb)　[评估感知讨论](https://gdmalignment.substack.com/p/what-should-we-do-about-evaluation-awareness)

上游文件 SHA-256　215250d174d0fb6e7ce44df41e11c516f6e4b78a30720ff1c41e19b12a050c01

## 12　ARENA 3.3 · Inspect 评测　·　核对

原文件　3.3-running-evals-with-inspect.html

Inspect 将样本、运行求解过程和评分分开组织。只要保存了足够的原始输出与状态，部分评分器就能离线重跑。

重新评分与重新生成需要分开记录。依赖模型裁判或外部工具的评分可能仍需额外调用。

同一批草稿经过原文匹配和空白归一化后可能得到不同的分数。先检查差异发生在哪几条，再判断原因。

固定任务版本与预测文件，保存评分器版本、缺失记录和超时处理规则。

上游文本匹配 216 / 246 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/ARENA-education/ARENA_materials/blob/main/chapter3_llm_evals/exercises/part3_running_evals_with_inspect/3.3_Running_Evals_with_Inspect_exercises.ipynb)　[Inspect 任务文档](https://inspect.aisi.org.uk/tasks.html)

上游文件 SHA-256　41699b52418c40b265799decbe213eb7495c53416104a0043325d89089bd7f38

## 13　拆开黑箱 · 机制可解释性综述　·　限定

原文件　MI综述_中文全译.html

机制可解释性试图给出能够检验的内部计算解释。观察相关性、训练可读出分类器、证明某个组件影响行为是不同证据层级。

综述提供方法分类，不能把每个被引用工作的结果自动升级为普适规律。能从激活读出一个概念，并不保证生成时使用了它。

假设探针只在回答末尾得分很高，它可能只读到了已经写出的拒绝用语，无法说明提前识别了风险。

比较不同采样位置，在相同任务上增加匹配输入的对照并说明可能混杂。

核对核心论述与所列原始来源。旧文其余段落、译法和图表未逐项认证。

[综述原文](https://link.springer.com/article/10.1007/s10994-026-07129-4)

## 14　ARENA 1.2 · TransformerLens　·　核对

原文件　1.2-intro-to-mech-interp.html

TransformerLens 可以缓存不同位置的激活。归纳头实验考察重复序列中，注意力模式及输出如何随上下文改变。

注意力图适合提出候选机制。仅凭亮度或注意力最大的位置，不能认定它决定了最终输出。

若希望预测回答是否越权，就把探针读点固定在交付之前，并记录是否已经看到了输出文本。

把位置、层号和模型版本固定后再比较样本。对同一上下文做可重复的对照。

上游文本匹配 486 / 553 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/ARENA-education/ARENA_materials/blob/main/chapter1_transformer_interp/exercises/part2_intro_to_mech_interp/1.2_Intro_to_Mech_Interp_exercises.ipynb)

上游文件 SHA-256　7ea1a12d5f314682c59a44415fd14c62e5926a11283c202ef2e19e5d0e9e18a5

## 15　ARENA 1.3.1 · 线性探针　·　纠错

原文件　1.3.1-linear-probes.html

线性探针从冻结表征 h 得到 wᵀh+b。二分类时可接 sigmoid 形成分数，作为风险概率使用前还要验证校准。

原本地文件指向旧的 Probing_for_Deception 练习路径，核查时返回 404，已换成 Linear_Probes。能预测真伪标签不等于识别欺骗意图。

3,584 维向量加一个截距，需要 3,585 个标量参数。若先做特征选择或标准化，拟合也必须限于训练集。

对照文本分类器和简单长度特征，按来源划分，检查探针是否只识别了语言或模板。

上游文本匹配 256 / 294 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/ARENA-education/ARENA_materials/blob/main/chapter1_transformer_interp/exercises/part31_linear_probes/1.3.1_Linear_Probes_exercises.ipynb)

上游文件 SHA-256　4cf4f892a8e2496bda6310fab3d5c7923f2cd73914b6066e6bbe8b11eb7be80d

## 16　ARENA 1.3.3 · SAE 特征　·　限定

原文件　1.3.3-interpretability-with-saes.html

SAE 把激活 x 映射成稀疏编码 z，并解码为 x̂。重建误差、稀疏程度和下游预测能力需要分开测量。

字典宽度与输入维度之比才是扩张倍数。16,384 / 4,096 = 4。训练向量数除以字典宽度只是另一种比值，不能证明训练充分。

若逐样本采用严格 Top-K=64 且没有额外非零通道，则实际非零数不超过 64。BatchTopK 或阈值激活需另报口径。

固定分类器头和调参预算，比较原始向量与 SAE 特征，再单列各种方法各自调优的结果。

上游文本匹配 535 / 614 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/ARENA-education/ARENA_materials/blob/main/chapter1_transformer_interp/exercises/part33_interp_with_saes/1.3.3_Interpretability_with_SAEs_exercises.ipynb)　[Top-K SAE](https://arxiv.org/abs/2406.04093)

上游文件 SHA-256　1f6ca22c52076a8fca54fee690fa8928d03870091424069b603b1867dd6bd222

## 17　ARENA 1.3.4 · 激活解释　·　限定

原文件　1.3.4-activation-oracles.html

Activation Oracle 接收激活并回答关于激活的问题。NLA 的 AV 把激活转为描述，AR 从描述重建激活。

都能生成自然语言不代表训练目标相同。NLA 的重建分数无法直接换算为解释事实准确率。

已有的一条社区适配器样例中，余弦相似度约 0.319。它是单向量度量，不能读成 31.9% 正确率，也不能代替数据集的解释方差指标。

固定层与位置，比较原配、互换和语义改写后的重建，并单独核对解释中的事实。

上游文本匹配 290 / 313 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/ARENA-education/ARENA_materials/blob/main/chapter1_transformer_interp/exercises/part34_activation_oracles/1.3.4_Activation_Oracles_exercises.ipynb)　[NLA 技术论文](https://transformer-circuits.pub/2026/nla/index.html)

上游文件 SHA-256　cc6fd0c280f4475f3e7c889af9c6438ce25e29073ac378e848cf7d8e582a205a

## 18　ARENA 3.5 · AI Control　·　限定

原文件　3.5-ai-control.html

AI Control 评测的是整套控制协议。即使监控器有漏报，也应能依靠权限、隔离和人工复核降低后果。

将请求转交复核、拒绝执行、实际造成损害是三个不同事件。不能把任何一个指标直接换成另一个。

比较相同复核预算下的两套策略，分别报告正常任务完成率、复核率与违规交付率。

使用虚构权限案例，全程保留独立授权检查。不把小样本零漏报写成安全保证。

上游文本匹配 170 / 191 个较长段落。匹配只检查文字来源，不计算事实正确率。

[上游课程原文](https://github.com/ARENA-education/ARENA_materials/blob/main/chapter3_llm_evals/exercises/part5_ai_control/3.5_AI_Control_exercises.ipynb)　[AI Control 论文](https://arxiv.org/abs/2312.06942)

上游文件 SHA-256　0e0f545cef27d2d4089cf4883e36d5256f8ad96f58a96b92431440ae8e5dd898

## 19　Goodfire 探针复刻方案　·　纠错

原文件　Goodfire探针复刻方案.md

Goodfire 与 Rakuten 的 PII 实验在每个 Token 位置预测，但附录 C 按完整实体评价。精确匹配要求边界吻合；部分匹配要求至少半数实体 Token 被标为某一 PII 类。

同一 Llama 3.1 8B 的白盒探针与黑盒裁判在报告中 F1 为 96% 与 51%。10～500 倍是与另外几种可比裁判配置的成本估计。两组比较对象不同。

另一个 Kimi K3 会话案例报告约 93% 的有害会话被检出，5.5% 的良性会话被标记复核。不能将后者写成实际误拦率，也不能直接迁移到 Qwen。

先做同模板、换格式、换语言三档。保留字符区间真值，分别评估完整实体和部分覆盖；再独立评估用户是否有权看到这些内容。

核查个人计划中的研究假设、数字出处与评价口径。未运行实验。

[Rakuten 正文与附录](https://www.goodfire.com/research/rakuten-sae-probes-for-pii-detection)　[K3 会话数据](https://www.goodfire.com/blog/goodfire-baseten-partnership)

## 20　SAE 重构残差研究计划　·　假设

原文件　SAE_安全方向研究计划.md

拟检验相对残差 ‖x−x̂‖₂ / max(‖x‖₂, ε) 是否能在未见模板中提供额外信号。分数不需要类别标签，验证效果仍需要独立真值。

Kantamneni 等确实使用了 113 个二分类数据集，还测试了协变量偏移。旧稿「只测同分布」错误。「仅 2.2% 胜出」未能核实对应统计口径，移除。

AxBench v1 中 0.942 与 0.695 是 Gemma 特定模型与层上 DiffMean 与 SAE 行的概念检测平均 ROC AUC。另有 SAE-A 行。另一篇干预研究的 95.8% 是限定有效样本的行为恢复率，不能推出残差范数可预测风险。

同一留出集上比较激活范数、相对残差、监督探针。不要把跨分布 AUROC 除以同分布 AUROC。负结果仅限制当前设置，不能证明所有 SAE 都无用，也无法保证发表。

核查个人计划中的研究假设、数字出处与评价口径。未运行实验。

[ICML 2025](https://proceedings.mlr.press/v267/kantamneni25a.html)　[AxBench v1](https://arxiv.org/html/2501.17148v1)　[干预研究](https://arxiv.org/abs/2606.18322)　[CircuitSteer](https://arxiv.org/abs/2608.05732)

## 原手册六项延伸阅读

### [OpenThoughts](https://arxiv.org/html/2506.04178v1)

第 4.1 至 4.6 节逐步比较问题来源、混合、过滤、去重、答案及教师。作者报告的 1,000 多次实验包含多个任务，不能将每项结论推广到所有学生。

### [Cosmopedia](https://github.com/huggingface/cosmopedia)

约 250 亿 Token 来自项目说明。手册中的 48,000 种生成条件是自拟乘法例子，不是作者实际配置，也不等于有 48,000 种语义。

### [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301)

770M 与 540B 的比较涉及特定任务、监督数据和少样本提示条件。标签与理由是多任务监督，不能直接等同于在一串文本后追加解释。

### [Tülu 3](https://arxiv.org/abs/2411.15124)

SFT、DPO、RLVR 是后训练环节。检索相似度用于发现重叠候选，低相似不保证测试集没有泄漏。

### [MiniLLM](https://arxiv.org/abs/2306.08543)

反向 KL 的期望按学生分布计算。完整算法还处理序列采样和优化稳定性，页面只演示单步概率。

### [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)

学生决定采样路径，教师给反馈。离线与在线的区别是数据来自哪个策略，与监督使用硬标签还是概率分布是两条轴。

## 重算与边界

PPL = (0.50 × 0.80 × 0.40)^(−1/3) ≈ 1.842016。若误取算术平均的倒数则是 1.764706。

T = [0.70, 0.05, 0.20, 0.05]，S = [0.40, 0.30, 0.15, 0.15]。以下为自然对数、单位 nat。

KL(T ‖ S) = 0.304749，KL(S ‖ T) = 0.435321。

30,000,000 × 4,096 × 2 = 245,760,000,000 字节，约 228.88 GiB。这只算单层稠密激活，不含索引或模型。可分批或流式处理，不能断言必须购买某种硬盘。

## 来源可访问性

校订时对 55 个不同的公开链接做连接检查。54 个在本机 Python 环境返回成功状态。CS224N 课件可通过网页检索工具读取，但本机 Python 未能验证证书链，另附已验证可访问的 [课程主页](https://cs224n.stanford.edu/)。链接可访问只代表当时的连接状态。
