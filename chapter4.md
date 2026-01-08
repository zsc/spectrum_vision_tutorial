# Chapter 4：生成式视觉模型在频谱上的用法：Diffusion / GAN / VAE / AR

## 1. 开篇段落

在之前的章节中，我们学会了如何将音频“翻译”成图像（频谱图）。现在，我们将进入最激动人心的环节：**像生成图像一样生成音频**。

如果说前几章是把音频处理变成了“图像识别”问题，那么本章则是把音频创作变成了“图像绘制”问题。借助 Stable Diffusion、Midjourney 等视觉模型的辉煌战果，我们能否用同样的逻辑——去噪、对抗生成、潜在空间插值——来捏造声音？

答案是肯定的，而且这正在引发音频领域的革命。本章将详细解构如何利用 **Diffusion Models（扩散模型）** 和 **GANs（生成对抗网络）** 在频谱域进行创作。我们将深入探讨从“画出频谱”到“听见声音”的关键桥梁——**Vocoder（声码器）**，并重点讲解如何利用 **Inpainting（修补）** 和 **Outpainting（续写）** 技术，实现类似 Photoshop 的音频编辑体验。

**本章学习目标**：
1.  **架构迁移**：理解 U-Net 和 Transformer 如何从处理像素迁移到处理时频块（Time-Frequency Patches）。
2.  **声码器（Vocoder）机制**：掌握为什么“相位恢复”是视觉转音频中最大的“拦路虎”，以及神经声码器如何解决它。
3.  **可控编辑（Conditioning）**：学习如何通过文本（Text-to-Audio）或参考音频（Audio-to-Audio）来控制生成结果。
4.  **掩码策略（Masking）**：掌握利用 mask 进行音频修复、改词和局部重绘的核心技巧。

---

## 2. 文字论述

### 2.1 范式转换：把音频当“图像域”做生成

在传统音频 DSP（数字信号处理）中，生成声音通常意味着振荡器叠加或物理建模。而在深度学习时代，我们有两种主流路线：
1.  **Waveform Domain（波形域）**：直接预测一维采样点（如 WaveNet）。优点是相位完美，缺点是计算量极这一巨大（每秒 44100 个点），且很难捕捉长程音乐结构。
2.  **Spectrogram Domain（频谱域）**：**这是本教程的重点**。我们将音频压缩为二维图像（Mel-Spectrogram），大大降低了数据维度，并允许利用成熟的视觉生成架构。

#### 能做什么 vs 不能做什么
*   **能做什么（视觉强项）**：
    *   **纹理合成**：视觉模型擅长纹理。在音频里，雨声、风声、人群嘈杂声、合成器 Pad 音色，本质上就是“时频纹理”。
    *   **局部连贯性**：卷积神经网络（CNN）非常擅长处理局部关系，这对应着音色（Timbre）的平滑度。
*   **不能做什么（视觉盲区）**：
    *   **精确的相位关系**：频谱图丢弃了相位。
    *   **硬因果逻辑**：图像可以“从中间画”。但音频的混响尾音（Reverb tail）必须紧跟在干声之后；和弦的解决必须遵循乐理逻辑。如果像画图一样随意拼贴，听起来会像“倒放”或“跳针”。

### 2.2 Diffusion on Spectrogram：扩散模型的音频化演进

目前音频生成的 SOTA（State-of-the-art）方案大多基于 **Latent Diffusion** 或 **Pixel-level Diffusion**。

#### 2.2.1 核心流程可视化

想象把一张清晰的梅尔谱图，逐渐盖上一层层雪花点（高斯噪声），直到它变成一张完全的“白噪声图”。Diffusion 模型的任务就是学会这个过程的**逆过程**。

```text
[ 正向过程：加噪 (Forward Diffusion) ]
t=0 (清晰谱) -> t=50 (模糊) -> t=100 (几乎是噪点) -> t=1000 (纯高斯噪声)
(这个过程是固定的数学公式，不需要训练)

[ 逆向过程：去噪 (Reverse Denoising) ]
输入: 纯噪声 (x_T) + 条件 (Text: "A jazz saxophone solo")
      |
      v  <-- [ U-Net 神经网络 ] 预测: "这张图里的噪声长什么样？"
      |
减去预测的噪声 -> 得到稍微清晰一点的图 (x_T-1)
      |
      v ... 重复 50-100 次 ...
      |
输出: 清晰的梅尔谱 (x_0)
```

#### 2.2.2 架构调整：从 Vision 到 Audio
直接拿生成人脸的 U-Net 用行不行？行，但通常需要修改：

1.  **卷积核的设计 (1D vs 2D)**：
    *   **2D Conv**：把频谱图完全当图片。适用于音乐生成，因为音乐在频率轴（和声）和时间轴（旋律）都有复杂的局部结构。
    *   **1D Conv**：通常在频率轴方向是全连接或作为 Channel 处理，只在时间轴卷积。这对语音合成（TTS）更常见，因为语音的共振峰结构相对固定，主要变化在时间上。
2.  **注意力机制 (Attention)**：
    *   图像生成通常用 Spatial Attention。
    *   音频生成需要 **Long-range Attention**。因为第 1 秒的鼓点节奏，必须和第 10 秒的鼓点对齐。普通的 CNN 感受野（Receptive Field）不够大，会导致节奏越跑越偏。

### 2.3 Condition & Guidance：如何听懂人话

怎么让模型生成“钢琴”而不是“狗叫”？这就涉及到 **Conditioning（条件注入）**。

#### 2.3.1 Cross-Attention 机制
这就像给画家旁边站了一个指挥。
*   **Text Encoder** (如 CLAP, T5)：把文字 "Epic orchestral music" 变成向量序列。
*   **Cross-Attention 层**：在 U-Net 的每一层，图像特征都会去“查询”文字向量。
    *   *U-Net*: "我现在正在画低频区域，应该画什么？"
    *   *Text Emb*: "画得厚重一点，是大提琴。"

#### 2.3.2 Classifier-Free Guidance (CFG)
这是控制“听话程度”的关键参数（通常在推理时调节）。
*   **原理**：模型同时预测两个结果：
    1.  **有提示词的预测**（基于 "钢琴"）
    2.  **无提示词的预测**（基于 "空"）
*   **公式**：`最终输出 = 无提示 + scale * (有提示 - 无提示)`
*   **音频中的直觉**：
    *   `scale` 低（~1-3）：生成结果多样，富有想象力，但可能跑题。
    *   `scale` 高（~7-10）：严格遵循文本，特征鲜明，但可能导致纹理过度饱和（炸麦、失真）。

### 2.4 Vocoder 与相位：从“蓝图”到“大厦”

这是纯视觉任务中不存在的步骤。你生成了一张完美的 80-band Mel-spectrogram，这只是一张 $80 \times T$ 的矩阵。如何变回声音？

#### 2.4.1 为什么不能直接逆变换？
标准 STFT 包含 **幅度（Magnitude）** 和 **相位（Phase）**。Mel-spectrogram 只有幅度，不仅丢了相位，还压缩了频率轴（Mel filterbank）。
*   如果强行用 **Griffin-Lim** 算法（一种通过迭代估计相位的数学方法）：声音会听起来像“带着金属面具在水下说话”，充满人工伪影（Artifacts）。

#### 2.4.2 Neural Vocoder（神经声码器）
我们需要一个独立的神经网络来充当“渲染器”。

*   **HiFi-GAN (目前的主流)**：
    *   **Generator**：输入 Mel 谱，通过反卷积上采样，输出波形。
    *   **Discriminator**：以不同的周期（Multi-Period）和尺度（Multi-Scale）去判别波形是真的还是生成的。
    *   *特点*：推理速度极快，适合实时，音质 crisp（清脆）。
*   **Diffusion Vocoder (如 WaveGrad)**：
    *   直接在波形层面做扩散，用 Mel 谱做条件。
    *   *特点*：音质天花板，但慢。

> **Rule of Thumb**: 
> **Vocoder 决定了音质的上限**。如果你生成的频谱图很完美，但 Vocoder 是用 16kHz 语音训练的，你喂给它 44.1kHz 的音乐谱，出来的结果就是灾难。务必使用与你的任务采样率、内容类型（语音 vs 音乐）匹配的 Vocoder。

### 2.5 Inpainting & Outpainting：音频编辑的核心

这是 Vision LLM / 视觉算法迁移到音频最直接的应用场景。

#### 2.5.1 Inpainting（修补/替换）
在频谱图上挖个洞（Mask），让 Diffusion 模型去填。

*   **Time-Masking (竖条遮挡)**：
    *   *场景*：某个词读错了；某段旋律弹错了；中间有个短暂的电流声。
    *   *操作*：Mask 掉 t1 到 t2 时间段，输入 prompt "correct lyrics"，模型重新生成这段频谱。
    *   *难点*：**边界缝合**。如果新生成的波形相位与前后不连续，会有 "Click" 声。通常需要在波形域做微小的 Cross-fade。

*   **Frequency-Masking (横条遮挡)**：
    *   *场景*：去除去除高频嘶嘶声；去除低频嗡嗡声；**Super-resolution (超分)**。
    *   *操作*：Mask 掉 8kHz 以上的区域，让模型“脑补”出高频谐波。这就是音频超分辨率的原理。

#### 2.5.2 Outpainting（续写）
给一段 5 秒的音频，生成接下来的 5 秒。

*   **原理**：
    1.  创建一个 10 秒的画布。
    2.  前 5 秒填入已知频谱。
    3.  Mask 掉后 5 秒。
    4.  Diffusion 去噪时，强制前 5 秒保持原样，只更新后 5 秒。
*   **挑战**：模型往往“记不住”前 5 秒的速度和调性，导致续写的部分“跑调”或“乱拍”。这通常需要更长的 Context Window 或专门的 Global Attention 机制。

### 2.6 SDEdit / Image-to-Image for Audio

视觉里的 img2img 是“把草图变照片”。音频里则是 **Timbre Transfer（音色转换）**。

*   **流程**：
    1.  输入一段“哼唱”的旋律频谱 (Source)。
    2.  加上 50% 的噪声（破坏细节，保留轮廓/音高）。
    3.  输入 Prompt: "Violin solo"。
    4.  去噪。
*   **结果**：旋律线（轮廓）还在，但纹理（音色）变成了小提琴。
*   **应用**：Demo 变编曲、男声变女声、Lo-fi 质感添加。

---

## 3. 本章小结

1.  **频谱即画布**：我们可以将 U-Net、Transformer 等视觉架构直接用于 Mel-spectrogram，实现音频生成。
2.  **Vocoder 是渲染器**：必须区分“声学模型”（生成谱）和“声码器”（生成波形）。没有好的 Vocoder，再好的生成模型也出不来好声音。
3.  **掩码（Mask）即编辑**：Inpainting 不仅是修复，更是改词、换音、去噪的通用范式。
4.  **维度陷阱**：虽然像处理图像一样处理音频，但必须时刻警惕时间轴的连续性和因果性，这是音频独有的约束。

---

## 4. 练习题

### 基础题（熟悉概念）

1.  **Vocoder 的必要性**：
    *   如果不使用 Neural Vocoder，而是保留 STFT 变换时的原始相位（假设你能获取到），直接做逆变换（iSTFT），效果会怎样？这在“生成”任务中可行吗？
    *   <details><summary>Hint</summary>如果在“编辑/重建”任务中保留了原始相位，iSTFT效果最好。但在“从零生成”任务中，因为没有原始相位，所以不可行，必须用 Vocoder 或 Griffin-Lim。</details>

2.  **Masking 实战**：
    *   如果你想把一段录音变成“电话音质”（高低频切除），你应该在频谱图的哪里画 Mask？这属于 Inpainting 任务吗？
    *   <details><summary>Hint</summary>Mask 掉低频（如 <300Hz）和高频（>3400Hz）。这不完全是 Inpainting（因为不需要模型填补），这更像是一种通过 Mask 进行的 Filtering（滤波）。但如果让模型去“填补”这些区域使其变得清晰，那就是 Super-resolution Inpainting。</details>

3.  **CFG Scale**：
    *   在使用 Text-to-Audio 模型时，如果你发现生成的音乐节奏感很强，但音质听起来很像“炸麦”或过于饱和，你应该调大还是调小 CFG Scale？
    *   <details><summary>Hint</summary>调小。过高的 CFG 会导致特征分布过于极端，体现在频谱上就是幅值过大，导致听感失真。</details>

### 挑战题（深入思考）

4.  **一致性难题**：
    *   为什么用 Image Inpainting 模型（如 SD Inpainting）直接修补频谱图时，经常会出现“节奏断裂”？（例如：原本是 4/4 拍，修补后丢了一拍）。从卷积神经网络的特性角度分析。
    *   <details><summary>Hint</summary>标准 2D CNN 具有平移不变性，关注局部纹理。它不知道“小节”和“拍子”这种全局的长程网格概念。除非模型有专门的位置编码（Positional Encoding）或由 Global Attention 覆盖足够长的时间窗。</details>

5.  **Loop 生成**：
    *   如果你想生成一个可以无缝循环（Loopable）的 4 秒 Drum Loop，你应该如何在 Diffusion 的生成过程中施加约束？
    *   <details><summary>Hint</summary>在 U-Net 的卷积层使用 Circular Padding（循环填充），让图片的最左边能“看到”最右边，从而保证生成的频谱首尾衔接。</details>

6.  **Few-shot 风格迁移**：
    *   参考视觉的 DreamBooth 或 LoRA，如果想训练一个小模型，专门生成“周杰伦风格”的频谱，你需要准备什么样的数据？在这个任务中，Text Encoder 起到什么作用？
    *   <details><summary>Hint</summary>需要准备高质量的、只有该风格的音频切片（Spectrograms）。Text Encoder 需要绑定一个特殊 token（如 "in sks style"），通过 finetune 把这个 token 注入到 U-Net 的 Attention 层中。</details>

---

## 5. 常见陷阱与错误 (Gotchas)

### 5.1 动态范围灾难 (The Decibel Trap)
*   **错误**：直接把线性幅度的 STFT 扔进模型训练，或者 Log 变换后没有做正确的归一化。
*   **后果**：模型无法收敛，或者生成出一片死寂。
*   **解释**：声音的动态范围极大（0 到 100+ dB）。
*   **Debug**：
    1.  必须做 Log-Compression：`log(S + epsilon)`。
    2.  必须做 Normalization：统计整个数据集的 Mean 和 Std，将数据归一化到 `N(0, 1)` 或线性缩放到 `[-1, 1]`。这是 Diffusion 模型工作的数学前提。

### 5.2 棋盘格伪影 (Checkerboard Artifacts)
*   **现象**：频谱图上出现规律的网格状纹理，听起来有高频的“滋滋”声或金属泛音。
*   **原因**：这是反卷积（Transposed Convolution）层的经典问题。当 Kernel Size 不能被 Stride 整除时，输出会有重叠不均。
*   **Debug**：在可视化频谱时放大检查高频区域。解决方案是使用 `Upsample + Conv` 代替 `Transposed Conv`。

### 5.3 采样率混淆
*   **错误**：用 22.05kHz 的配置生成频谱，却用 44.1kHz 的 Vocoder 去还原。
*   **后果**：声音变成“花栗鼠”（速度变快，音调变高）或者“慢动作恶魔音”。
*   **Rule of Thumb**：频谱的 Hop Size（帧移）和采样率必须与 Vocoder 的预训练设置严格一致。比如 Hop Size 256 在 22k 采样率下代表 11.6ms，但在 44k 下只代表 5.8ms。

### 5.4 忽视 Padding
*   **现象**：生成的音频首尾出现奇怪的静音或爆音。
*   **原因**：CNN 在处理边缘时使用了 Zero-padding，导致边缘信息分布与中间不同。
*   **Debug**：生成稍微长一点的音频（如生成 5.5 秒），然后切掉首尾（取中间 5 秒）。
