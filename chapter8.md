# Chapter 8：RAG 与 Tool-call Agent：把 DAW 当 Photoshop，把工具链变成“可编排的动作”

## 1. 开篇：从“黑盒生成”到“白盒编辑”

在前面的章节中，我们学会了如何把音频看作频谱图进行生成。然而，在专业的音频工程（Audio Engineering）领域，**生成（Generation）** 往往只占工作的 10%，剩下的 90% 是 **编辑与混音（Editing & Mixing）**。

如果不引入工具调用（Tool-use），让 LLM 直接生成频谱图或波形来完成“混音”或“降噪”任务，就像是让 Midjourney 直接输出一张“经过修图后的照片”，而不是在 Photoshop 中建立一个可调节的图层。

**本章核心理念：**
我们将构建一个 **Audio Agent**，它不直接“画”出声音，而是扮演一个**制作人（Producer）** 的角色。它坐在调音台前，手握无数插件（Tools），通过 **RAG** 翻阅“混音秘籍”，并像人类工程师一样拥有“听-诊-治-验”的反馈回路。

**本章学习目标：**
1.  **架构设计**：掌握 Audio Agent 的核心架构，特别是“分轨（Stems）并发处理”模式。
2.  **RAG 策略**：学会构建“信号处理配方（Recipes）”和“风格参考（Assets）”的向量检索库。
3.  **Prompt 工程**：如何将人类感性的听觉形容词（“温暖”、“空气感”）翻译成 Agent 可执行的物理参数（“250Hz +3dB”、“12kHz High Shelf”）。
4.  **反馈闭环**：构建基于音频指标（Metric-based）的自我修正机制。

---

## 2. 为什么音频更需要工具调用（深度解析）

在音频领域，**可逆性（Reversibility）** 和 **相位一致性（Phase Coherence）** 是最高法则。

### 2.1 端到端模型（E2E）的致命弱点
*   **相位破坏**：Diffusion 生成的频谱图在转回波形时（Vocoder），往往会丢失原始录音的微小相位关系，导致立体声场塌陷或产生金属音（Metallic Artifacts）。
*   **不可解释性**：如果客户说“人声太亮了”，E2E 模型只能重新生成一次，你无法精确控制“只把 3kHz 衰减 2dB”。
*   **计算昂贵**：为了去一个底噪而运行 50 步 Diffusion 采样，在工程上是极度浪费的。

### 2.2 工具调用（Agent + DSP）的绝对优势
*   **无损画质**：Agent 调用 EQ 或压缩器，是在原始高采样率音频上进行数学运算，**完全保留**未被修改频段的细节。
*   **参数解耦**：所有的操作都是参数化的（Frequency, Q, Ratio, Threshold）。这使得工作流可以被存储、修改、甚至迁移到不同的 DAW 中。
*   **音频版“非破坏性编辑”**：Agent 的输出不是一个新的音频文件，而是一个 `EDL (Edit Decision List)` 或 `Graph`，比如 `[Load Audio] -> [Cut 0:05-0:10] -> [Apply EQ] -> [Render]`。

---

## 3. 音频工具生态图谱：Agent 的“感知”与“行动”

一个强大的 Agent 需要两类工具：**传感器（Sensors）** 用来“听”，**执行器（Effectors）** 用来“做”。

### 3.1 传感器：Agent 的“耳朵”
在视觉 Agent 中，我们有 CLIP 或 VQA 模型。在音频 Agent 中，我们需要提取特征让 LLM 理解当前的声音状态。

| 工具名称 | 功能描述 | 视觉类比 | 输出示例 |
| :--- | :--- | :--- | :--- |
| **Spectral Analyzer** | 分析频率分布 | 直方图 (Histogram) | `{"low_energy": -10dB, "high_energy": -40dB}` (说明声音发闷) |
| **Loudness Meter** | 测量响度 (LUFS/RMS) | 亮度计 | `-24 LUFS` (说明声音太小) |
| **SNR Estimator** | 估算信噪比 | 图像噪点分析 | `12dB` (说明背景很吵) |
| **Beat/Tempo Tracker** | 提取 BPM 和网格 | 边缘检测/网格提取 | `120 BPM, Grid_Offset: 0.05s` |
| **ASR + Diarization** | 语音转写与说话人区分 | OCR + 目标检测 | `[{"spk": "A", "text": "Hello", "start": 0.5}]` |

### 3.2 执行器：Agent 的“双手”
除了基础的剪切拼接，我们需要将专业的 DSP（数字信号处理）插件工具化。

1.  **修复类 (Restoration)** - *对应的视觉操作：修复画笔、去噪*
    *   `De-noise`: 频谱减法，去除持续性噪音。
    *   `De-reverb`: 去除房间混响，让声音变干。
    *   `De-click/De-pop`: 修复瞬态爆音（如喷麦、黑胶爆豆声）。

2.  **塑形类 (Shaping)** - *对应的视觉操作：色彩平衡、曲线、对比度*
    *   `Parametric EQ`: 核心工具。控制明暗（高频/低频）和音色。
    *   `Compressor`: 核心工具。控制动态范围（把小声提上来，把大声压下去），增加“质感”。
    *   `Gate`: 噪音门。低于阈值的声音直接切除（类似视觉的抠图阈值）。

3.  **空间与创意类 (Spatial & Creative)** - *对应的视觉操作：滤镜、模糊、图层样式*
    *   `Reverb`: 增加空间感。
    *   `Delay`: 回声。
    *   `Stereo Imager`: 调整立体声宽度。

4.  **AI 专用类 (Neural Ops)** - *对应的视觉操作：语义分割、Inpainting*
    *   `Stem Separation`: 分离人声/伴奏/鼓/贝斯。**这是 Agent 处理复杂混音的前置步骤。**
    *   `Voice Conversion`: 变声。
    *   `Generative Inpainting`: 填补缺失片段。

---

## 4. RAG 在音频系统中的高级应用

普通的 RAG 检索文本，Audio RAG 检索 **“声音的元数据”** 和 **“处理链路”**。

### 4.1 检索策略 A：基于语义的“配方（Recipe）”检索
用户经常使用抽象词汇：“把这个声音变得像 **老式收音机**” 或 “要一种 **赛博朋克** 的感觉”。
LLM 不一定知道“赛博朋克”对应的 DSP 参数，我们需要一个向量库：

*   **Key (Embedding)**: "Old radio, lo-fi, 1950s broadcast, telephone effect"
*   **Value (JSON Recipe)**:
    ```json
    [
      {"tool": "EQ", "params": {"high_pass": 300, "low_pass": 3000}},
      {"tool": "Distortion", "params": {"drive": 0.4, "type": "tape"}},
      {"tool": "Mono", "params": {"active": true}}
    ]
    ```

### 4.2 检索策略 B：基于音频特征的“参考（Reference）”检索
用户上传一段音频：“我想让我的声音听起来像**这段录音**”。
*   **Query**: 用户音频的 Embedding (CLAP / Audio2Vec)
*   **Retrieval**: 在库中寻找声学特征最接近的参考音频。
*   **Action**: 提取参考音频的 `Impulse Response (IR)` 或 `EQ Curve`，并应用到用户音频上（这就是著名的 **EQ Match** 技术，现在可以通过 RAG 实现自动化）。

### 4.3 检索策略 C：Few-shot 修复案例库
针对棘手的修复问题（如复杂的风噪），单纯的 prompt 很难描述。
*   **RAG 内容**: 存储成对的 `(Input_Spec_Snapshot, Action_Sequence)`。
*   **用法**: 当 Agent 检测到类似的低频湍流噪声特征时，RAG 检索出历史成功的修复参数：“上次遇到这种风噪，我们用了 80Hz 24dB/Oct 的高通滤波，外加多段压缩。”

---

## 5. Agent 编排模式：从线性到并行

音频处理往往是非线性的。为了像人类工程师一样工作，我们需要更高级的编排。

### 5.1 模式一：分轨并发处理 (Map-Reduce / Stems Workflow)
这是音频处理最独特的地方。处理一首完整的歌，必须先拆解，再分别处理，最后合并。

```mermaid
graph TD
    A[Input Mix] --> B(Tool: Demucs Separation)
    B --> C1[Vocal Stem]
    B --> C2[Drums Stem]
    B --> C3[Bass Stem]
    B --> C4[Other Stem]
    
    subgraph Vocal Agent
    C1 --> D1[De-esser] --> E1[Compressor] --> F1[EQ Air Boost]
    end
    
    subgraph Drums Agent
    C2 --> D2[Transient Shaper] --> E2[Parallel Comp]
    end
    
    F1 --> G(Mixer / Summing)
    E2 --> G
    C3 --> G
    C4 --> G
    G --> H[Master Limiter] --> I[Output]
```
*   **视觉类比**: 就像 PS 里把前景、背景、人物分层，分别调色，最后合并。

### 5.2 模式二：ReAct 听觉反馈闭环 (The "Golden Ear" Loop)
Agent 不应盲目自信。它需要“做完听一下”。

1.  **Observation (听)**: 运行 `LoudnessMeter`，发现响度 -24 LUFS（太小）。
2.  **Thought (想)**: "目标是 -14 LUFS，我需要增加 10dB 增益，但要注意不要削波（Clip）。"
3.  **Action (做)**: `Tools.Gain(db=10)`。
4.  **Observation (再听)**: 运行 `PeakMeter`，发现峰值达到 +2dB（削波了！）。
5.  **Correction (修正)**: "增益太多导致失真。我需要回滚，改用限制器（Limiter）或者分两步增益。"
6.  **Action (修正做)**: `Tools.Undo()`, `Tools.Limiter(threshold=-1.0, gain=10)`。

---

## 6. Prompt Engineering：将“形容词”映射为“参数”

这是 Few-shot 最能发挥作用的地方。我们需要教 LLM 音频工程的“行话”。

### 6.1 系统提示词 (System Prompt) 模板

```markdown
You are an expert Audio Engineer Agent.
Your goal is to process the input audio based on the user's request using the available tools.

**RULES OF PHYSICS & DSP:**
1. "Warmth" (温暖) usually means boosting Low-Mids (200Hz-500Hz).
2. "Brightness/Air" (明亮/空气感) means boosting Highs (>8kHz).
3. "Punchy" (有力) means slow attack, fast release on a Compressor.
4. "Distance" (距离感) implies cutting Highs and adding Wet Reverb.
5. NEVER allow the signal to peak above 0dBFS.

**OUTPUT FORMAT:**
Return a JSON sequence of actions.
```

### 6.2 文本到参数的 Few-shot 映射

**User**: "这人声听起来像是闷在盒子里的。"
**Assistant (Few-shot)**:
*   *Diagnosis*: "Boxy" frequencies usually resonate around 400Hz - 600Hz.
*   *Plan*: Use EQ to cut muddy frequencies.
*   *Action*: `[{"tool": "EQ", "type": "bell", "freq": 500, "gain": -3.0, "Q": 2.0}]`

**User**: "让声音更近一点，贴耳一点。"
**Assistant (Few-shot)**:
*   *Diagnosis*: Proximity requires less reverb and controlled dynamics.
*   *Plan*: Use Compressor to flatten dynamics and bring up details.
*   *Action*: `[{"tool": "Compressor", "threshold": -20, "ratio": 4.0, "attack": 5, "release": 50}]`

---

## 7. 案例分析：构建“播客一键精修” Agent

假设我们要构建一个全自动处理播客录音的 Agent。

### 7.1 工作流定义
1.  **清理 (Cleanup)**: 去除底噪、去除口水声、去除超低频（<80Hz）。
2.  **一致性 (Consistency)**: 两个说话人音量要平衡。
3.  **美化 (Polishing)**: 增加人声磁性，压住尖锐齿音。
4.  **母带 (Mastering)**: 响度统一到 -16 LUFS。

### 7.2 执行轨迹 (Execution Trace)

> **Step 1: 全局分析**
> Agent 调用 `Diarization` 和 `SpectrumAnalyzer`。
> *发现*: Speaker A 音量正常但有电流噪；Speaker B 音量太小且高频刺耳。
>
> **Step 2: 针对性修复 (Stems Pattern)**
> *   对 Track A: 调用 `De-noise(profile='hum')`。
> *   对 Track B: 调用 `Gain(db=+6)` 然后 `De-esser(freq=6000Hz)`。
>
> **Step 3: 混合与胶合 (Mixing)**
> 将 A 和 B 混合。调用 `Compressor(glue_mode=true)` 让两轨声音融合。
>
> **Step 4: 最终检查 (Mastering Loop)**
> Agent 测量 LUFS 为 -18。
> 决定调用 `Limiter(target=-16LUFS)`。
> 再次测量 LUFS 为 -16.1。**任务完成**。

---

## 8. 本章小结

1.  **Agent 是指挥家**：它不生产声音，它指挥工具。这解决了生成式音频目前最大的“可控性”难题。
2.  **分层思维**：遇到复杂音频，先分离（Demucs/Spleeter），再处理，再合并。这是音频 Agent 的标准范式。
3.  **知识库的质变**：RAG 不再只是问答，而是检索“DSP 参数预设”和“风格特征向量”。
4.  **闭环至关重要**：没有“听觉反馈（Observation）”的 Agent 只是一个随机的脚本运行器。必须引入测量工具。

---

## 9. 练习题

### 基础题
1.  **工具选择**：用户抱怨录音中有持续的“嗡嗡”声（像冰箱运行的声音）。你应该让 Agent 调用什么工具？
    *   *Hint*: 这种噪声在频谱上通常表现为固定的横线或低频隆起。
2.  **参数映射**：用户指令是“让声音更有电话里的感觉”。请写出对应的 EQ（均衡器）大致设置。
    *   *Hint*: 电话的频响范围很窄，通常是 300Hz 到 3400Hz。
3.  **流程排序**：在处理人声时，`Compressor`（压缩器）和 `De-noise`（降噪器）谁应该放在前面？为什么？
    *   *Hint*: 压缩器会提升安静部分的音量（Make-up Gain）。

### 挑战题
4.  **Prompt 设计**：设计一个 System Prompt，能够让 LLM 理解并执行“Sidechain Compression（侧链压缩）”的概念。
    *   *背景*: 侧链压缩是指“当鼓声响起时，贝斯声自动变小”。
    *   *要求*: Prompt 需要引导 Agent 识别出“谁是触发源（Source）”、“谁是受控方（Target）”，并调用正确的工具路由。

5.  **RAG 架构**：设计一个“模仿明星音色”的 RAG 系统。不仅仅是 Voice Conversion，还要模仿其“后期处理风格”（比如某位歌手总是喜欢很多混响，或者非常干的声音）。描述你的向量库应该存什么，以及检索后如何应用。

<details>
<summary>点击展开答案提示</summary>

**基础题答案：**
1.  **De-noise (Spectral Subtraction)** 或 **High-pass Filter** (如果是纯低频)。不建议用 Gate，因为嗡嗡声是持续的。
2.  **High-pass (低切)** at 300Hz, **Low-pass (高切)** at 3.4kHz, 可能会加一点 **Distortion (失真)** 模拟信号劣质感。
3.  **De-noise 应该在 Compressor 之前**。因为 Compressor 会把小信号（包括底噪）提上来，如果在压缩之后降噪，底噪会变得忽大忽小（呼吸效应），更难去除。

**挑战题思路：**
4.  *Prompt 思路*: "When user asks for 'ducking', 'pumping', or 'space for drums', identify the **Trigger Track** (usually Drums/Kick) and the **Target Track** (usually Bass/Synth). Use the `Sidechain` tool: `Sidechain(source=Drums, destination=Bass, threshold=-20dB)`."
5.  *RAG 思路*: 向量库不仅存音色的 Embedding，还要存 **"Reverb/Dry-Wet Ratio"**, **"EQ Balance"** 等统计特征。检索时，Retrieval 1 拿到音色模型做 VC，Retrieval 2 拿到混响参数（比如 IR 脉冲）做 DSP 后期渲染。
</details>

---

## 10. 常见陷阱与错误 (Gotchas)

### 10.1 延迟与上下文爆炸 (Context Explosion)
*   **问题**: 试图把整个长音频的详细频谱数据塞进 LLM 的 Context Window。
*   **解决**: 只给 LLM 喂“统计摘要”（如平均频谱、峰值、BPM）或“关键帧截图”。Agent 只需要知道“这里有噪音”，不需要看到每一帧噪音。

### 10.2 过度处理 (Over-processing)
*   **问题**: Agent 叠加了太多的插件，导致相位混乱或产生数字失真。
*   **Rule of Thumb**: 设定 `MAX_TOOLS_PER_CHAIN = 3`。如果 3 个工具解决不了问题，通常是策略错了，而不是工具不够多。

### 10.3 忽略音频格式 (Sample Rate Mismatch)
*   **问题**: 模型输出 24kHz 的频谱，但工具链在处理 44.1kHz 的工程。
*   **解决**: Agent 的第一步和最后一步必须是 `Resample` 和 `FormatCheck`。

### 10.4 "Lookahead" 问题
*   **问题**: 实时流式处理中，Agent 还没听到爆音就已经发生了。
*   **解决**: 音频 Agent 通常需要 buffer（缓冲区），比如 0.5秒到 1秒的 Lookahead，以便有时间分析并决定是否开启 Limiter。
