# 在发送之前 · 从可解释性到 AI 控制

一部以企业邮件为线索的研究短片。时间码取每节开始的整秒。历史部分选取与可解释性和运行时监督相关的工作，按问题分支叙述。影片没有覆盖整个 AI 安全史。

## 逐段阅读

- **00:00｜一封真实但不该发出的邮件**　情境及编号均为虚构。正确性、授权和可执行性需要分别检查。
- **00:27｜信息能被读出吗**　[Alain & Bengio · Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644)。冻结主网络，在隐表示上训练分类器。要在独立样本上检验读出能力。00:46 的路牌是类比，因果主张还需要干预和对照。
- **01:01｜组成电路**　[Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/)。边缘、弧线、脸的组合是原创示意。
- **01:19｜叠加**　[Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)。二维五箭头只表示非正交方向，玩具模型的现象不自动推广到所有网络。
- **01:38｜稀疏自编码器**　[Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html)。五个亮格是示意，稀疏程度由训练目标和架构决定。
- **01:56｜稳定性**　[同数据训练出的 SAE 学到不同特征](https://arxiv.org/abs/2501.16615) · [ICLR 版本](https://openreview.net/forum?id=EjInprGpk9)。约三成只涉及论文中 Llama 3 8B、131K 字典的特定设置。特征匹配率不等于解释正确率。
- **02:16｜控制协议**　[AI Control: Improving Safety Despite Intentional Subversion](https://arxiv.org/abs/2312.06942)。影片把监督问题改编为邮件场景，原论文研究代码任务。这里的“故意破坏”是威胁模型假设。
- **02:34｜教学推算**　10,000 条请求中有 100 条违规，抓住 90 条，漏掉 10 条。9,900 条正常请求中有 198 条误报，9,702 条正确放行。召回率 90%，误报率 2%，警报精确率 90 ÷ (90 + 198) = 31.25%。设定每条请求一次判断，未实测任何模型。
- **03:07｜微调与回归测试**　[Emergent Misalignment](https://openreview.net/forum?id=aOIJ2gVRWW) · [代码](https://github.com/emergent-misalignment/emergent-misalignment)。在特定实验中出现的行为变化，图中轨迹没有数值含义。
- **03:26｜自然语言自编码器**　[Anthropic 概述](https://www.anthropic.com/research/natural-language-autoencoders) · [技术全文](https://transformer-circuits.pub/2026/nla/index.html)。AV 从激活生成文字，AR 从文字重建激活。文字可供复核，也可能带入原文中没有的内容。
- **03:45｜个人实验**　使用此前魔搭记录的 Qwen2.5-7B-Instruct 与社区 [AV v2](https://huggingface.co/anicka/nla-qwen2.5-7b-L20-av-v2)、[AR v2](https://huggingface.co/anicka/nla-qwen2.5-7b-L20-ar-v2)，从零计数的 block 20，末词 the。输入为 “On a clear autumn evening we walked past the market, crossed the old stone bridge, and watched the sun disappear behind the”。画面摘录末段。日语指令与电影为解释大意。余弦约 0.318564，角度约 71.4°，用两向量张成的平面作图。未重跑，单样本不能估算总体错误率，也不能当成作者原版权重的成绩。
- **04:18｜评估感知**　[Evaluation Awareness in Language Models Has Limited Effect on Behaviour](https://arxiv.org/abs/2605.05835)。只讨论推理文字中明确表达的评估感知及论文测过的行为。示意对话为改写。没有表达出来的评估感知仍然是独立问题。
- **04:39｜为什么满分还不够**　附 cases.jsonl，六对合成草稿均含受限码。按权限直接判断可得 12/12。下一轮应补有权和无权两种收件人收到公开摘要的情况，并按模板分组留出。比较规则、文本分类器与加入探针后的漏报、误报和延迟。05:16 为拟议的控制流程，真实发送前应由独立权限服务验证最终内容和收件人。
 
## 本机复现

在 Windows 上用 PowerShell 7 进入解压后的文件夹，使用 Python 3.11 和系统字体微软雅黑、Bahnschrift、Georgia、宋体。保留分句音频即可离线重绘，无需 GPU 或模型权重。先确保已安装下列依赖。

```powershell
python -m pip install numpy Pillow imageio-ffmpeg
python -X utf8 sound.py
python -X utf8 film.py sheet 1 7 10 13 14 17
python -X utf8 film.py 0 20
python -X utf8 finish.py
```

film.py 的场景范围从零开始，右端不包含。sheet 生成 inspect.jpg。sound.py 合成配乐、混音、时间轴和字幕。finish.py 在当前目录写入 before-send.mp4、封面和章节文件。画面内已有字幕，SRT 用于剪辑。
 
旁白为本地合成语音，见 [Kokoro 中文版](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) 与 [sherpa-onnx 模型说明](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html)。可选重新合成时安装 sherpa-onnx，把 kokoro-int8-multi-lang-v1_1 解压到同名子目录。narration.txt 每段一个场景，每行一句。将要替换的 take 文件移到备份目录后运行 python -X utf8 voice.py，已有分句会跳过。修改后重新执行上述渲染步骤。
