# Appendix B：Prompt 模板库与工程指南 (Zero-shot / Few-shot / Tool-call)

**文件名**：`chapter14.md`

## 1. 引言：构建“视听通感”的桥梁

在“把音频当图像处理”的范式中，Prompt Engineering 的核心挑战在于**模态翻译**。模型“看”到的是频谱图（Spectrogram），而用户“听”到的是声音。因此，优秀的 Prompt 必须充当翻译官，将用户的听觉意图（“太闷了”、“有回声”）转化为视觉特征（“高频能量缺失”、“时间轴上的拖尾模糊”）。

本附录旨在提供一套工业级的 Prompt 构建指南，分为三个层次：
1.  **语义层（Semantic）**：描述声音的内容与情感。
2.  **视觉层（Visual/Spectrogram）**：描述频谱图的纹理、几何结构与光影。
3.  **参数层（Parametric）**：描述 DSP 工具的具体参数。

---

## 2. 核心预备知识：视听通感词典 (Visual-Audio Dictionary)

在编写 Prompt 之前，必须掌握这套映射关系。将这些术语嵌入到你的 System Prompt 中，能显著提高模型的理解力。

| 听觉描述 (Auditory) | 视觉/频谱描述 (Visual/Spectrogram) | 对应 Prompt 关键词 |
| :--- | :--- | :--- |
| **响亮 / 大声 (Loud)** | **亮 / 高强度 (Bright / High Intensity)** | `high pixel intensity`, `vibrant colors` (in heatmaps) |
| **安静 / 沉默 (Quiet)** | **暗 / 黑色 (Dark / Black / Void)** | `near-zero amplitude`, `dark regions`, `background` |
| **低沉 / 厚实 (Bass)** | **底部亮 (Bottom-heavy)** | `energy concentrated < 200Hz`, `bright bottom band` |
| **明亮 / 刺耳 (Bright)** | **顶部亮 (Top-heavy)** | `energy present > 5kHz`, `high-frequency detail` |
| **打击感 / 瞬态 (Punchy)** | **垂直锐利线条 (Vertical sharp lines)** | `sharp vertical transients`, `clear onset edges`, `no blurring` |
| **混响 / 空间感 (Reverb)** | **水平拖尾 / 模糊 (Horizontal smear)** | `horizontal decay tails`, `time-axis blurring`, `diffuse texture` |
| **爆音 / 点击声 (Click)** | **贯穿全频的细垂直线 (Vertical line)** | `thin vertical artifact`, `full-spectrum spike` |
| **嗡嗡声 / 电流声 (Hum)** | **持续的水平横线 (Horizontal line)** | `continuous horizontal line`, `fixed frequency band` |
| **人声 / 乐器 (Harmonic)** | **平行的水平波浪线 (Parallel wavy lines)** | `stacked harmonics`, `layered curves`, `pitch contours` |
| **白噪声 / 嘶嘶声 (Noise)** | **均匀的颗粒感 / 雾状 (Grainy / Foggy)** | `speckled texture`, `random noise floor`, `TV static look` |

---

## 3. Zero-shot Templates：直接指令与分析

适用于：Vision LLM (GPT-4o, Claude 3.5 Sonnet, Gemini 1.5 Pro) 直接分析频谱图，或指导生成模型。

### 3.1 频谱图质量诊断与审计 (QA & Diagnosis)
让模型充当“质检员”，找出音频中的问题区域。

> **System Prompt**:
> You are an expert Audio Engineer specializing in spectral analysis. You interpret Log-Mel Spectrograms where the X-axis is Time and the Y-axis is Frequency (0Hz - 22kHz).
>
> **User Prompt Template**:
> **Task**: Diagnostic Analysis of the provided spectrogram.
> **Observation Target**:
> 1.  **Noise Floor**: Identify if there is a persistent horizontal line (Hum) or scattered grainy texture (Hiss) in the background. If yes, estimate the frequency range.
> 2.  **Artifacts**: Look for any abrupt, thin vertical lines that span the entire frequency range (Clicks/Pops).
> 3.  **Frequency Cutoff**: Identify if the visual texture abruptly turns black above a certain frequency (e.g., > 16kHz suggesting MP3 compression).
>
> **Output Format (JSON)**:
> ```json
> {
>   "issues_detected": ["hum", "click", "low-pass_cutoff"],
>   "hum_frequency_approx": "50Hz - 60Hz",
>   "click_timestamps_relative": ["0.2s", "1.5s"],
>   "bandwidth_limit": "16kHz (indicative of 128kbps compression)",
>   "visual_reasoning": "Observed a solid bright line at the very bottom..."
> }
> ```

### 3.2 文本生成频谱图的描述 (TTA / Texture Generation)
用于控制 Diffusion 模型生成特定质感的音频。

> **Template**:
> **Core Subject**: {{SOUND_EVENT}} (e.g., A jazz saxophone solo).
> **Acoustic Texture (Visual Mapping)**:
> - **Harmonics**: Rich, stacked parallel curves indicating a warm tone.
> - **Transients**: Soft onset, not too sharp vertical edges (legato phrasing).
> - **Background**: Complete blackness (studio quality, no noise).
> - **Frequency Balance**: Even distribution from low-mids (300Hz) to presence (4kHz).
> **Negative Prompt**: Static noise texture, blurred horizontal smearing (reverb), disjointed lines, vertical grid patterns.

---

## 4. Few-shot Templates：上下文学习与编辑

这是本教程最关键的部分。通过提供“处理前”和“处理后”的样本，教会模型具体的**编辑逻辑**。

### 4.1 复杂噪声去除 (Pattern-based Denoising)
适用于非稳态噪声（如警报声、鸟叫声混入），传统滤波器难以处理，需要模型识别特定的“形状”并移除。

> **System Prompt**:
> You are an intelligent spectrogram editor. Your goal is to separate the "Signal" (Human Speech) from the "Interference" (Background Alarm).
>
> **Few-shot Examples**:
>
> **Example 1**:
> - **Input Image Description**: Spectrogram containing wavy horizontal lines (Speech) layered with a repeating, chevron-shaped pattern (Siren).
> - **Edit Instruction**: "Remove the chevron-shaped patterns. Keep the wavy lines intact."
> - **Output Visual Goal**: Only the wavy lines remain. The areas where the siren was are replaced by background black or interpolated speech texture.
>
> **Example 2**:
> - **Input Image Description**: Speech harmonics overlaid with vertical wide-band distinct rain noise stripes.
> - **Edit Instruction**: "Suppress the vertical rain stripes, preserving the horizontal harmonic continuity."
> - **Output Visual Goal**: Rain stripes reduced in intensity; speech harmonics remain continuous.
>
> **Current Task**:
> - **Input Image**: [Attached Image]
> - **Observation**: The image contains speech mixed with a high-frequency chirp (bird song, appearing as short, high-pitched curves > 4kHz).
> - **Command**: Identify and mask out the high-frequency chirps while preserving the lower frequency speech harmonics.
> - **Output**: Provide the binary mask coordinates or the edited spectrogram description.

### 4.2 风格迁移：从“干音”到“复古磁带” (Style Transfer)
教会模型如何添加特定的“缺陷美”。

> **Template**:
> **Task**: Apply a "Vintage Cassette Tape" effect to the input spectrogram.
>
> **Style Reference (Visual Definition)**:
> 1.  **Bandwidth Limiting**: Cut off all visual information above 12kHz and below 100Hz (make those regions black).
> 2.  **Noise Floor**: Add a layer of light, uniform grainy texture (tape hiss) across the entire image, specifically visible in silence gaps.
> 3.  **Saturation/distortion**: Slightly thicken the harmonic lines (add saturation harmonics) and introduce micro-wobble to horizontal lines (Wow & Flutter effect).
>
> **Input**: {{CLEAN_DIGITAL_RECORDING}}
> **Action**: Transform the input according to the visual definition above.

### 4.3 音频 Inpainting / 掉字修复 (Contextual Repair)
利用周围的上下文（Context）来推断缺失部分。

> **Template**:
> **Context**: The provided spectrogram has a rectangular "hole" (masked region) where the audio dropped out.
> **Surrounding Context**:
> - **Left (Pre-mask)**: Ending of a harmonic structure, pitch trending downwards.
> - **Right (Post-mask)**: Beginning of a new phoneme, pitch stable.
> **Task**: Inpaint the masked region.
> **Generation Logic**:
> 1.  **Continuity**: Connect the harmonic lines from Left to Right. If the pitch trends down, continue that slope.
> 2.  **Texture Match**: Match the pixel intensity (loudness) of the generated area to the immediate neighbors.
> 3.  **Avoid Artifacts**: Do not generate vertical bright lines (clicks) at the mask boundaries. Smooth blending is required.

---

## 5. Tool-call / Agent Templates：编排与推理

当模型无法直接操作像素，或者需要高质量、无损处理时，使用 RAG + Agent 模式调用 DAW 工具链。

### 5.1 自然语言 -> 信号处理链 (Chain of Tools)
将模糊的形容词映射为物理参数。

> **System Prompt**:
> You are the AI backend for a Digital Audio Workstation (DAW). You have access to a library of signal processing tools.
> **Tools Available**:
> - `EQ(frequency, gain_db, q_factor, type=['peak', 'shelf', 'cut'])`
> - `Compressor(threshold_db, ratio, attack_ms, release_ms)`
> - `Reverb(room_size, wet_dry_mix, decay_time_s)`
> - `Distortion(drive_db, mix)`
>
> **Rules of Thumb (RAG Knowledge)**:
> - "Muddy" (浑浊) -> Cut Low-Mids (200-400Hz).
> - "Harsh" (刺耳) -> Cut High-Mids (2kHz-4kHz).
> - "Radio Voice" -> High Pass @ 500Hz + Low Pass @ 3kHz + Heavy Compression.
> - "Distant" -> High Reverb Wet mix (>30%) + Low Pass Filter.
>
> **User Request**: "{{USER_INPUT}}" (e.g., "Make my voice sound like I'm announcing inside a giant cathedral.")
>
> **Reasoning Chain (CoT)**:
> 1.  **Analyze Intent**: "Giant cathedral" implies a very large space with long decay tails. "Announcing" implies the voice needs to remain somewhat intelligible despite reverb.
> 2.  **Map to Params**:
>     - Reverb: Large room size (0.9), Long decay (3.0s), Wet mix (40%).
>     - EQ: To prevent muddiness in a large reverb, cut low frequencies (< 100Hz).
> 3.  **Refinement**: Add a slight pre-delay to separate dry vocal from reverb tail for clarity.
>
> **JSON Output**:
> ```json
> {
>   "processing_chain": [
>     {
>       "tool": "EQ",
>       "parameters": {"frequency": 100, "gain_db": -12, "type": "high_pass"}
>     },
>     {
>       "tool": "Reverb",
>       "parameters": {"room_size": 0.9, "wet_dry_mix": 0.4, "decay_time_s": 3.0}
>     }
>   ]
> }
> ```

### 5.2 智能剪辑与对齐 (Intelligent Editing)
涉及时间轴操作的 Agent。

> **Task**: Remove all silence and filler words ("um", "uh") from the podcast recording.
> **Tools**: `VAD_Segmenter`, `ASR_Transcriber`, `Audio_Cutter`, `Crossfader`.
> **Execution Plan**:
> 1.  **Detection**: Run `ASR_Transcriber` with timestamps enabled. Identify segments labeled as "um" or "uh".
> 2.  **Refinement**: Run `VAD_Segmenter` to find silence gaps > 0.5s.
> 3.  **Action**:
>     - For fillers: Cut the segment [start, end].
>     - For silence: Truncate to max 0.2s.
> 4.  **Smoothing**: Apply `Crossfader` (duration=0.05s) at every cut point to prevent "clicking" artifacts (visualized as vertical lines in spectrogram).

---

## 6. 负向提示库 (Negative Prompts Library)

在生成式音频（如 AudioLDM, Stable Audio）或图像到频谱的修复中，负向提示至关重要。

### 6.1 频谱图伪影 (Visual Artifacts -> Audio Issues)
这些是只有在频谱图中才会出现的特定视觉问题，会导致严重的声音崩坏。
*   `Checkerboard artifacts`: 棋盘格伪影（导致金属机械音，常见于 Deconvolution 操作）。
*   `Phase discontinuity`: 相位不连续（导致声音忽大忽小或含糊不清）。
*   `Vertical grid lines`: 垂直网格线（导致周期性的 Click 噪音）。
*   `Blurred transients`: 模糊的瞬态（导致打击乐器失去冲击力，变成“噗噗”声）。
*   `Spectrogram tearing`: 频谱撕裂（黑块或空白，导致声音突然消失）。

### 6.2 通用音频质量 (General Audio Quality)
*   `Low fidelity, low bitrate, mp3 artifacts, dithering noise`.
*   `Muffled, distant, underwater sound`.
*   `Clipping, distortion, over-saturated`.
*   `Reverb, echo, room ambience` (当需要干音时).

---

## 7. 高级技巧：Chain-of-Density 提示法

为了在有限的 Token 内让模型理解复杂的音频纹理，可以使用密度链方法。

> **Prompt**:
> "Describe the audio texture represented by this spectrogram.
> **Iteration 1**: Write a brief sentence describing the main event.
> **Iteration 2**: Rewrite the sentence, adding details about frequency range and dynamics.
> **Iteration 3**: Rewrite again, incorporating specific visual descriptors like 'harmonics spacing', 'transient sharpness', and 'noise floor intensity'.
> **Final Output**: The Iteration 3 description."

---

## 8. 练习题

**练习 1：从视觉到参数 (Zero-shot)**
你看到一张频谱图，其 4000Hz 到 8000Hz 之间有极其强烈的能量（显得非常亮），听起来非常刺耳（Sibilance/齿音）。请编写一个 Tool-call Prompt，调用 `De-esser` 或 `EQ` 工具来修复它。
*Hint：你需要描述目标频率范围，并要求衰减（Gain reduction）。*

**练习 2：Few-shot 风格克隆**
你需要将一段普通钢琴曲变成“老旧收音机里传来的声音”。请设计由三部分组成的 Few-shot Prompt：
1. 描述干净钢琴谱的样子。
2. 描述收音机噪声谱的样子（带通滤波+底噪）。
3. 指导模型将两者融合（叠加噪声+应用滤波 Mask）。

**练习 3：Agent 异常处理**
编写一个 Agent System Prompt，规定当用户要求“去除人声”但工具（如 Demucs）分离失败（残留过多）时的 **Fallback（回退）策略**。
*Hint：如果分离后的 `vocals` 轨道能量仍高于阈值，尝试调用另一个更激进的 `EQ` 切除中频，或向用户报告“无法完全分离”。*

**答案（折叠）**
<details>
<summary>点击查看参考答案</summary>

*   **练习 1 答案**:
    Prompt: "用户音频在 4kHz-8kHz 频段存在过强的能量堆积（齿音）。请配置 EQ 工具：使用 Peaking Filter，中心频率设为 6000Hz，Q值设为 2.0，增益（Gain）设为 -6dB 以抑制刺耳感。或者调用 De-esser，阈值设为 -20dB，频率范围 4k-8k。"
*   **练习 2 答案**:
    Instruction: "Transform the input piano spectrogram to match the 'Old Radio' reference style."
    Example 1 (Input): "Full range (20Hz-20kHz) clear harmonic lines."
    Example 2 (Target Style): "Band-limited (300Hz-3kHz only). Areas outside this band are black. Overlay a constant semi-transparent grainy noise texture across the visible band."
    Task: "Apply the Band-limiting mask and Noise texture from Example 2 to the Input."
*   **练习 3 答案**:
    System Prompt: "...Step 2: Check Separation Quality. Calculate the average RMS of the separated vocal track. If RMS > -30dB (meaning vocals are still present), trigger Fallback Plan A: Apply a dynamic EQ cut of -10dB at 1kHz-3kHz on the instrumental track. If still failing, return message: 'Separation imprecise, applied fallback EQ suppression.'"

</details>

---

## 9. 常见陷阱 (Gotchas)

1.  **“看起来很美”陷阱**：扩散模型生成的频谱图可能视觉上非常平滑漂亮，但由于忽略了**相位（Phase）**的一致性，通过 Vocoder 还原后听起来像机器音。
    *   *Fix*: 在 Prompt 中强调“Phase coherence”（虽然很难直接控制），或者配合使用基于 Latent 的 Audio Diffusion 模型，而不是纯图像模型。
2.  **时间尺度的混淆**：频谱图的 X 轴拉伸会极大地改变听感（变速）。在 Prompt 中如果未指定 aspect ratio 或时长，生成的音频可能忽快忽慢。
    *   *Fix*: 总是指定 `duration` 或 `bpm` 约束。
3.  **对数 vs 线性频率**：音乐通常使用 Log 频率轴（符合人耳音高感知），而某些工业分析使用线性轴。如果 Prompt 没搞对，模型生成的“高频细节”可能会出现在错误的位置。
    *   *Fix*: 明确指定 `Log-Mel Spectrogram` 或 `Linear Spectrogram`。
