# Chapter 10：评估与指标：把图像指标迁移到音频要注意什么

## 1. 开篇段落：跨越“恐怖谷”的最后一公里

在之前的章节中，我们学习了如何像编辑图片一样编辑频谱图。然而，当你满怀信心地把一张修补得完美的频谱图扔进 Vocoder（声码器）转回声音时，可能会遇到音频领域的“恐怖谷”效应：频谱图看起来纹理清晰、结构完整，但听起来却有奇怪的金属音（Metallic artifact）、相位失真（Phasiness）或者像水下冒泡一样的咕噜声（Warbling）。

在计算机视觉（CV）中，"Looking good" 通常等于 "Being good"。但在音频信号处理（ASP）中，**“看起来对”只是必要条件，而非充分条件**。

本章的目标是构建一套多维度的评估体系。我们将打破单一的 Loss 评价模式，建立从**信号级（Signal-level）**、**感知级（Perceptual-level）**到**语义/意图级（Semantic/Intent-level）**的三层评估金字塔。特别是在 Agent 和 Few-shot 编辑的语境下，我们不仅要问“声音好听吗？”，还要问“Agent 听懂我的话并做对操作了吗？”。

---

## 2. 文字论述：多维评估体系

### 2.1 核心难点：波形、频谱与听感的非线性映射

为什么直接套用图像指标（如 MSE, PSNR, SSIM）经常失效？

1.  **平移不变性的差异**：
    *   **图像**：一只猫在图片左边还是右边，它是同一只猫。
    *   **音频**：波形左移或右移 10ms，虽然内容没变，但如果和参考信号做 MSE（均方误差），误差会无穷大。这导致波形级的 Loss 极难优化。
2.  **相位的隐形角色**：
    *   标准频谱图（Magnitude Spectrogram）丢弃了相位信息。两个幅度谱完全一样的音频，如果相位一致性不同，一个可能是清晰的人声，另一个可能是充满混响的噪声。
    *   **Vision Model 的盲区**：如果你用 Diffusion 生成频谱图，模型往往只保证幅度的合理性，而忽视了相邻帧之间的相位连续性约束（Phase Consistency）。

### 2.2 第一层：信号与频谱级指标（Signal & Spectrogram）

这是基础层，用于衡量“物理层面”的复原程度。

#### 2.2.1 Multi-Resolution STFT Distance (MR-STFT)
这是目前训练音频生成模型最核心的“感知损失”替代品。
*   **原理**：不要只看一张频谱图。我们要同时计算 3-5 种不同参数（Window Size, Hop Size）的 STFT Loss。
*   **直觉**：
    *   **大窗口（Large Window）**：捕获高频率分辨率，保证音高、谐波准确。
    *   **小窗口（Small Window）**：捕获高时间分辨率，保证瞬态（鼓点、爆破音）不被涂抹。
*   **公式概念**：$Loss = \sum_{i} (L_{sc}^i + L_{mag}^i)$，其中 sc 是谱收敛（spectral convergence），mag 是对数幅度距离。

#### 2.2.2 SISDR (Scale-Invariant Signal-to-Distortion Ratio)
在“音频分离”和“去噪”任务中的统治级指标。
*   **解决的问题**：模型生成的音频音量可能比原声小一半，MSE 会很大，但其实分离得很完美。SISDR 会自动缩放音量对齐后再计算误差。
*   **陷阱**：SDR 高不代表好听。它对**残留噪声**非常敏感，但对**削波失真**或**频谱缺失**（发闷）有时不够敏感。

### 2.3 第二层：感知与分布级指标（Perception & Distribution）

这一层模拟人类听觉或评估生成分布的真实性，对应视觉的 FID/Inception Score。

#### 2.3.1 FAD (Fréchet Audio Distance) —— 音频界的 FID
这是衡量**生成模型（如 AudioLDM, MusicLM）**质量的金标准。
*   **视觉对应**：FID (Fréchet Inception Distance)。
*   **工作原理**：
    1.  把一组“真实音频”和一组“生成音频”喂给一个预训练的音频分类器（如 VGGish 或 CLAP）。
    2.  提取倒数第二层的 Embedding 特征。
    3.  计算这两个特征分布（高斯分布假设）之间的距离。
*   **解读**：FAD 越低，说明生成的音频在“特征空间”里越像真实录音。它能同时捕捉**音质（Quality）**和**多样性（Diversity）**。
*   **注意**：FAD 不依赖配对数据（Reference-free），适合评估 Text-to-Audio 或无监督风格迁移。

#### 2.3.2 PESQ, STOI & POLQA —— 模拟人耳的打分
主要用于语音（Speech）任务。
*   **PESQ (Perceptual Evaluation of Speech Quality)**：由电信标准定义，模拟人耳对失真的感知。范围 -0.5 到 4.5。
*   **STOI (Short-Time Objective Intelligibility)**：关注“可懂度”，即能不能听清在说什么，而不是好不好听。
*   **局限**：这些指标是针对**窄带/宽带电话语音**设计的。对于 44.1kHz 的高保真音乐或歌声，PESQ 往往失效（分数封顶或随机波动）。对于高采样率任务，应使用 **VISQOL**。

### 2.4 第三层：意图与语义级指标（Intent & Semantics）—— 面向 Agent/RAG

这是 Vision-LLM 和 Audio Agent 特有的评估层。我们不只关心“声音”，更关心“动作”。

#### 2.4.1 CLAP Score (Contrastive Language-Audio Pretraining)
*   **视觉对应**：CLIP Score。
*   **用途**：衡量“音频 A”与“文本描述 B”的匹配度。
*   **场景**：
    *   Prompt: "一只在那边吠叫的狗" vs "一只在耳边吠叫的狗"。
    *   通过 CLAP 计算 embedding 相似度，看模型是否捕捉到了“空间感”的区别。

#### 2.4.2 自动化编辑验证（Instruction Following Metrics）
当 Agent 执行“把男声变成女声”或“去掉背景里的警笛声”时，如何自动判分？我们需要构建一个**Tool-based Evaluation Pipeline**。

| 编辑指令 | 验证工具 (Verifier) | 判据逻辑 |
| :--- | :--- | :--- |
| **"去除背景噪声"** | SNR Estimator / VAD | 编辑后非人声区域能量显著降低，且人声区域 MOS 预测分未显著下降。 |
| **"把这段话换成..."** | ASR (Whisper) | 对生成音频做转录，计算 WER (Word Error Rate) 是否接近 0。 |
| **"保留音色，只改内容"** | Speaker Encoder (Resemblyzer) | 计算编辑前后音频的 Speaker Embedding Cosine Similarity > 阈值。 |
| **"对齐到第3秒"** | Force Alignment Tool | 检查目标单词的 Timestamp 是否落在指定时间窗内。 |

---

### 2.5 视觉与音频指标对照全表

| 视觉概念 | 视觉指标 | 音频概念 | 音频推荐指标 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| **像素级还原** | L1 / L2 / MSE | **波形还原** | **Multi-Res STFT Loss** | 必须在频域多尺度对比 |
| **图像去噪质量** | PSNR / SSIM | **源分离质量** | **SI-SDR / SI-SNR** | 记得做尺度不变性处理 |
| **生成真实感** | FID (Fréchet Inception Dist) | **听感真实感** | **FAD (Fréchet Audio Dist)** | 需要 VGGish 或 CLAP backbone |
| **感知清晰度** | LPIPS | **语音可懂度** | **PESQ / STOI / VISQOL** | 仅限语音，音乐慎用 |
| **图文一致性** | CLIP Score | **音文一致性** | **CLAP Score** | 用于 TTA 或 Captioning |
| **无参考质量** | NIQE / BRISQUE | **无参考MOS** | **DNSMOS / NISQA** | 用模型预测人耳打分 |

---

## 3. 本章小结

1.  **分层评估策略**：训练用 MR-STFT Loss，验证用 FAD/PESQ，上线监控用 DNSMOS，语义检查用 CLAP/ASR。
2.  **不要相信单一指标**：SDR 极高可能意味着就把高频切掉了；FAD 极低可能意味着模型只是记住了训练集。必须看组合拳。
3.  **Agent 评估不仅是音质**：Agent 的核心是“执行准确性”。必须引入 ASR、Speaker Encoder 等下游任务模型作为“裁判员”。
4.  **采样率是大坑**：所有预训练指标模型（VGGish, PESQ 算法）都有固定的采样率要求（通常是 16k 或 48k）。必须严格重采样，否则分数无效。

---

## 4. 练习题

### 基础题（熟悉材料）

1.  **计算逻辑**：SI-SDR 中的 "Scale-Invariant" 是指什么？为什么在评估音频分离时，我们需要忽略音量的绝对大小？
2.  **指标选择**：你正在训练一个“文本生成音效”（Text-to-SFX）模型（如输入“爆炸声”生成声音）。你应该主要关注哪个指标来衡量生成的多样性和真实感？（A. PESQ, B. WER, C. FAD, D. L1 Loss）
3.  **听感对应**：STOI 指标满分是 1.0。如果一段语音的 STOI 是 0.6，PESQ 是 1.2，这通常意味着什么？（提示：听得清 vs 听着舒服）

### 挑战题（开放性思考）

4.  **Few-shot 评测设计**：
    *   场景：你做了一个“声音克隆”功能，用户上传 10 秒语音，模型生成任意文本的语音。
    *   问题：如何设计一个指标，既能惩罚“读错字”（Content Error），又能惩罚“不像该用户”（Timbre Error），还能惩罚“像个机器人”（Naturalness Error）？请给出一个加权公式的构想。

5.  **反向对抗测试**：
    *   有些模型为了刷高 PESQ 分数，会故意引入一种人耳听起来不自然但在 PESQ 算法中权重很低的噪声。请查阅资料或思考，什么样的处理可能会“骗过”传统的 DSP 指标但骗不过神经网络指标（如 DNSMOS）？

6.  **RAG 检索评估**：
    *   场景：你的 Agent 需要从 1000 个军鼓（Snare）采样中检索出一个“最像 80 年代迪斯科风格”的鼓。
    *   问题：你如何构建 Ground Truth？如果没有人工标注，能否利用现有的 Audio Tagging 模型来构建一种“伪标签”评估？

### 答案与提示

<details>
<summary><strong>点击展开详细解析</strong></summary>

1.  **SI-SDR 解析**：Scale-Invariant 指“尺度不变性”。音频的波形乘以一个常数（音量变大变小），其听感内容是不变的。如果在计算误差前不对齐音量，模型会把精力浪费在预测“音量大小”上，而不是“波形形状”上。SI-SDR 通过最小二乘法找到最佳缩放系数 $\alpha$，使得 $|\alpha \cdot \hat{y} - y|^2$ 最小，然后再计算信噪比。

2.  **答案：C. FAD**。
    *   A (PESQ) 是测语音质量的。
    *   B (WER) 是测语音内容的。
    *   D (L1) 无法衡量生成分布。
    *   FAD 衡量生成样本分布与真实样本分布的距离，最适合 Text-to-Audio。

3.  **听感对应**：STOI 0.6 (中等可懂) 但 PESQ 1.2 (极差音质)。这通常意味着声音充满了强烈的噪声或严重的机械失真，虽然你能勉强听出在说什么词，但听感非常刺耳或疲劳。这常见于过度的谱减法降噪残留。

4.  **Few-shot 综合指标公式构想**：
    $$Score = w_1 \cdot (1 - WER_{ASR}) + w_2 \cdot CosSim(Emb_{gen}, Emb_{ref}) + w_3 \cdot DNSMOS_{gen}$$
    *   **WER**: 使用 Whisper 等强力 ASR 模型转录，计算字错率。
    *   **CosSim**: 使用 Resemblyzer/d-vector 计算声纹相似度。
    *   **DNSMOS**: 使用微软的 DNSMOS 预测人耳自然度打分。
    *   *Gotcha*: 如果 WER 太高（根本听不懂），应该直接将总分置零，因为像不像已经没意义了。

5.  **对抗测试**：
    *   传统指标（如 PESQ）通常基于频域掩蔽效应。有些模型可能会在人耳不敏感的高频段填充静音，或者对相位进行特定的平滑，导致 PESQ 分数尚可，但声音听起来有“相位涂抹感”。
    *   神经网络指标（DNSMOS, NISQA）是基于大量人听数据训练的端到端模型，它们更容易捕捉到这些“非线性伪影”。

6.  **RAG 伪标签评估**：
    *   利用一个预训练的 CLAP 或 Audio Tagging 模型（如 PANNs）。
    *   **Query**: "80s disco snare".
    *   **Process**: 计算 Query Text Embedding 与 数据库中所有 Audio Embeddings 的相似度排序。
    *   **Evaluation**: 看你的 RAG Agent 检索出的样本，是否落在这个 CLAP 排序的前 10%。这叫 "R@k (Recall at k)" 评估，即便没有人工标注，也可以衡量相对准确性。

</details>

---

## 5. 常见陷阱与错误 (Gotchas)

### 5.1 The "Silence Hack" (沉默作弊)
*   **现象**：在去噪任务中，SDR 分数很高，但听起来断断续续。
*   **原因**：在信噪比极低的段落，模型发现预测“全静音”比尝试恢复语音得到的 Loss 更低（因为恢复语音往往伴随着残留噪声）。于是模型变得极其保守，把稍微不确定的语音段全切掉了。
*   **调试**：**必须检查 SIR (干扰抑制比) 和 SAR (伪影比)**。如果 SIR 很高但 SAR 很低，说明模型切得太狠了。

### 5.2 采样率不匹配 (Sample Rate Mismatch)
*   **致命错误**：你的生成音频是 24kHz，直接喂给了只接受 16kHz 输入的 FAD 计算代码。
*   **结果**：代码通常不会报错（只会把数据当 numpy 数组读入），但计算出的物理频率完全错位（原本的 8kHz 被当成了 5.3kHz）。得出的分数毫无意义。
*   **规则**：**Always explicitly resample** both prediction and target to the metric's required sample rate before evaluation.

### 5.3 动态范围差异 (Dynamic Range)
*   **现象**：频谱图生成的音频通常归一化到了 [-1, 1] 或 [-dB, 0dB]。但真实录音可能有不同的 Headroom。
*   **影响**：这会极大地影响基于幅度的 L1/L2 Loss，甚至影响某些对电平敏感的感知模型。
*   **建议**：在评估前，对所有音频做 **Loudness Normalization (e.g., -23 LUFS)**。

### 5.4 训练与评估的 Gap
*   **陷阱**：在训练时使用 Mel-Spectrogram L1 Loss，但在评估时只看 PESQ。
*   **问题**：Mel 谱压缩了高频细节且丢弃了相位。Loss 下降得很好，但重建出来的波形可能相位混乱。
*   **Rule of Thumb**：**训练用的 Loss 必须包含一部分时域信息或相位感知信息**（如 Multi-Resolution STFT Loss 或 Adversarial Loss），否则不要指望通过客观指标测试。

### 5.5 盲目信任 "无参考指标" (Blind Metrics)
*   **陷阱**：完全依赖 DNSMOS 或 NISQA。
*   **问题**：这些模型是基于特定数据集（通常是会议、电话）训练的。如果你评估的是“电影音效”或“电子音乐”，这些模型可能会因为没见过这种声音而给出极低分，或者把某种艺术性的失真（Distortion Guitar）判为低质量。
*   **建议**：Domain specific evaluation is key. 音乐用 FAD，语音用 PESQ/DNSMOS。
