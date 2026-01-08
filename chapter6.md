# Chapter 6：Few-shot Prompt Engineering：从“示例”获得可控音频编辑能力

## 1. 开篇段落

在将音频转换为频谱图（Spectrogram）或梅尔谱（Mel-spectrogram）之后，我们实际上已经进入了计算机视觉的领域。然而，仅仅拥有“图像”是不够的，我们需要一种方法告诉模型：“看着这张图，把它修好”或者“把这张图里的声音变成老唱片的感觉”。

在传统深度学习中，这通常意味着收集数千小时的成对数据来训练一个专用的 UNet 或 GAN。但在大模型时代，**In-Context Learning (上下文学习)** 赋予了我们新的超能力：**Few-shot (少样本/小样本) 提示工程**。

本章的核心逻辑在于：**我们不再通过编写复杂的算法或训练巨大的模型来定义音频处理规则，而是通过展示“视觉变化规律”来教会通用视觉模型如何编辑声音。**

你将学习到如何挑选那些“胜过千言万语”的示例图片，如何像排版杂志一样编排这些图片以激活模型的推理能力，以及如何利用“反例”和“思维链”来防止模型产生听觉幻觉。

---

## 2. 文字论述：Few-shot 在频谱域的深层逻辑

### 2.1 为什么“视觉示例”比“文字指令”更适合音频？

音频的主观性是工程落地的大敌。
- **文字的局限**：用户说“把声音变得*温暖*一点”。对于模型来说，“温暖”意味着什么？是提升 200Hz 的低频？是增加偶次谐波失真？还是稍微压缩动态？这存在巨大的语义鸿沟。
- **视觉的确定性**：如果你展示一张 [Input] 和一张 [Output] 的频谱图，模型通过像素级对比会发现：“哦，原来‘温暖’就是把 Y 轴底部（低频区域）的像素亮度提高 20%，同时把高频的尖刺平滑化。”

**Few-shot Prompting 的本质，是在推理阶段临时训练模型学习一个 $Image \to Image$ 的映射函数 $f(x)$。**

### 2.2 三种核心 Prompt 形态 (Morphologies)

我们在构建 Prompt 时，通常会根据任务类型选择以下三种结构之一：

#### 形态 A：风格/纹理迁移 (Texture Transfer)
*   **任务类型**：环境模拟（Reverb）、介质模拟（磁带/电话/黑胶）、声码器效果。
*   **逻辑**：模型需要学习一种全局的“纹理分布”。
*   **结构**：
    > "Input Image A is a dry recording. Reference Image B is a recording in a cathedral. Transform Input Image C to have the same blur patterns and decay trails as B."

#### 形态 B：成对指令编辑 (Paired Instructional Editing) —— **最常用**
*   **任务类型**：降噪、去混响、爆音修复、带宽扩展、人声分离。
*   **逻辑**：模型学习从“损坏状态”到“修复状态”的差分操作（Subtraction/Masking）。
*   **结构**：
    ```text
    [Example 1 Input (Noisy)] -> [Example 1 Output (Clean)]
    [Example 2 Input (Noisy)] -> [Example 2 Output (Clean)]
    [Target Input  (Noisy)] -> [Generate Output]
    ```

#### 形态 C：视觉思维链 (Visual Chain-of-Thought)
*   **任务类型**：复杂编辑（如：“先找到鸟叫声，把它删掉，然后用周围的环境声填补空缺”）。
*   **逻辑**：将一步到位的生成拆解为“定位-掩码-重绘”的过程，减少幻觉。
*   **结构**：
    1.  **Step 1**: Input Spec $\to$ Output Mask (黑白二值图，标出要修改的区域)。
    2.  **Step 2**: Input Spec + Mask $\to$ Inpainted Spec (最终结果)。
    *   *注：在 Prompt 中同时展示中间步骤（Mask），能显著提高复杂任务的成功率。*

---

### 2.3 选例原则：构建“最小充分差异集”

很多时候 Prompt 效果不好，不是模型笨，是老师（你）选的教材（示例）不好。仅仅随机选两个“去噪前/去噪后”的例子是远远不够的。

我们需要遵循 **“最小充分差异集” (Minimum Sufficient Difference Set)** 原则：

#### 1. 覆盖变化 (Invariance & Coverage)
模型非常容易“偷懒”学到错误的规律（伪相关性）。
*   **错误案例**：
    *   示例1：[男声+噪音] $\to$ [男声]
    *   示例2：[男声+噪音] $\to$ [男声]
    *   **模型推断**：任务是“去噪” **+** “把声音变成男声”。
    *   **后果**：当你输入[女声+噪音]时，输出变成了低沉的男声，或者基频被奇怪地拉伸了。
*   **修正策略**：示例必须包含**不同音高、不同乐器、不同语速**的样本，但**处理手段**保持一致。

#### 2. 负例与恒等映射 (Negative Constraints / Identity Mapping)
这是最容易被忽视的一点。一定要告诉模型“什么时候**不**该修”。
*   **场景**：自动降噪。
*   **问题**：如果只给[脏]$\to$[净]的例子，模型可能会变得“过度洁癖”，把干净录音里的呼吸声或高频空气感也当成噪音抹掉。
*   **解决方案**：加入**恒等示例 (Identity Example)**。
    *   [Example Clean Input] $\to$ [Example Clean Output] (原图，不做任何修改)。
    *   *潜台词*：“如果画面本身很干净（没有雪花点），就不要动它。”

#### 3. 边缘情况 (Edge Cases)
*   **静音段**：输入全是黑色（静音）时，输出也应是黑色。
*   **高动态**：输入非常响（颜色亮白）时，输出不应发生削波（Clipping）或色彩溢出。

---

### 2.4 编排技巧：Prompt 的“视觉语法”

Vision LLM 处理多图输入时，图片的排列方式（Layout）构成了它的“阅读顺序”。

#### 布局 A：垂直堆叠 (The Vertical Stack) —— 推荐用于频谱
将 Input 放上面，Output 放下面。
*   **优势**：由于频谱图的 X 轴是时间，Y 轴是频率。垂直堆叠可以让模型更容易对比**同一时间点**上的**频率成分变化**（眼睛上下扫视比左右扫视更容易对齐 X 轴）。
*   **ASCII 示意**：
    ```text
    User: Learn the denoising pattern.
    
    [Image: Example 1 Noisy Spec]  <-- X轴对齐
    [Image: Example 1 Clean Spec]  <-- X轴对齐
    
    [Image: Example 2 Noisy Spec]
    [Image: Example 2 Clean Spec]
    
    Now, process this:
    [Image: Target Noisy Spec]
    ```

#### 布局 B：水平拼接 (The Horizontal Stitch) —— 推荐用于续写/Outpainting
将 Input 放左边，Output 放右边（或直接拼成一张宽图）。
*   **优势**：符合时间的自然流动（从左到右）。适合让模型学习“时间上的连续性”。

#### 视觉锚点 (Visual Anchors)
为了帮助模型更精准地理解，可以在频谱图上**画辅助线**（这也是为什么我们说是“视觉”任务）。
*   **Grid Overlay**：在图上叠加淡淡的半透明网格，帮助模型定位节奏和时间刻度。
*   **Text Annotations**：直接在频谱图的特定区域写字（如在噪音频段上写 "Noise"），作为强注意力的引导。

---

### 2.5 实战模板库

以下是几种经典任务的 Prompt 构造模板（可直接用于 GPT-4o / Claude 3.5 Sonnet 等模型）：

#### 模板 1：智能降噪 (Denoise)
> **System**: You are an expert audio engineer AI. You process spectrograms to remove noise while preserving voice details.
> **User**: Here are examples of [Noisy Input] mapped to [Clean Output]. Note how the constant horizontal lines (hum) and scattered high-frequency dots (hiss) are removed, but the harmonic stacks (voice) are preserved sharp and intact.
>
> **Example 1 (Male voice, car noise):**
> [Img: Noisy_1]
> [Img: Clean_1]
>
> **Example 2 (Female voice, wind noise):**
> [Img: Noisy_2]
> [Img: Clean_2]
>
> **Example 3 (Already clean audio - Identity Mapping):**
> [Img: Clean_Reference]
> [Img: Clean_Reference]
>
> **Task**: Process the following target spectrogram using the same logic.
> [Img: Target]

#### 模板 2：老旧录音修复 (Restoration / De-click)
> **User**: The following images show how to remove vertical transient clicks (scratches) from vinyl recordings.
>
> **Instruction**: Look for thin, bright vertical lines that span the entire frequency range. Replace these lines with the texture of the immediately surrounding neighbors (inpainting). Do NOT blur the rest of the image.
>
> **Example 1:**
> [Img: Vinyl_Click]
> [Img: Vinyl_Restored]
>
> **Target:**
> [Img: Target_Spec]

#### 模板 3：Few-shot 风格克隆 (Style Cloning)
> **User**: Apply the EQ and texture curve of the Reference Style to the Content Audio.
>
> **Reference Style (Telephone Effect):**
> [Img: Phone_Spec] (Note: Band-limited to 300Hz-3kHz, high noise floor, high distortion)
>
> **Content Input:**
> [Img: High_Fidelity_Voice]
>
> **Output Requirement**: Keep the content (words/timing) of the Content Input exactly the same, but match the frequency range and pixel intensity distribution of the Reference Style.

---

## 3. 本章小结

1.  **思维转换**：不要试图用文字描述复杂的声音质感。把声音处理看作是一个**视觉模式识别**与**图像重绘**任务。
2.  **核心公式**：高质量的 Prompt = **清晰的视觉形态** (Pair/Stack) + **最小充分差异集** (正例+反例+覆盖度) + **严格的对齐**。
3.  **防守性设计**：永远加入“恒等映射”示例（Clean -> Clean），防止模型“修过头”或产生幻觉。
4.  **布局为王**：对于频谱对比，垂直堆叠通常优于水平排列；对于时间续写，水平排列更优。

---

## 4. 练习题

### 基础题 (50%) —— 建立直觉

**Q1. 视觉特征识别**
如果我们要构建一个“去齿音（De-esser）”的 Few-shot Prompt。
*   **问题**：你应该在示例频谱图中强调哪一部分的变化？
*   **提示**：齿音（"s", "sh", "ch"）在频谱图上通常表现为哪个频段的什么形状？
<details>
<summary><b>答案与解析</b></summary>
*   **答案**：应强调 **5kHz - 10kHz 高频区域** 的 **强垂直宽带噪嘴（blob/cloud）**。
*   **示例构建**：Before 图在这些位置应有极高亮度的云团；After 图应显示这些云团亮度降低（变暗），但没有完全消失（保留清晰度），且低频部分（元音）完全不变。
</details>

**Q2. 恒等映射的必要性**
*   **问题**：你在做一个“去除背景音乐，保留人声”的 Prompt。你提供了 3 个 [混合 -> 人声] 的示例。当你输入一段**纯人声（无伴奏）**时，模型输出的声音听起来变得很干、很细，低频也没了。为什么？如何通过加一个例子解决？
<details>
<summary><b>答案与解析</b></summary>
*   **答案**：模型学到了“做减法”的惯性，试图从本来就很干净的人声里强行“减去”点什么（通常误伤了人声的低频共鸣）。
*   **解决**：加入一个 [纯人声 -> 纯人声] 的示例，明确告诉模型：如果已经是纯人声，请原样输出 (Passthrough)。
</details>

**Q3. 布局逻辑**
*   **问题**：为什么在做“修复爆音”任务时，建议使用垂直堆叠（Vertical Stack）而不是水平拼接？
<details>
<summary><b>答案与解析</b></summary>
*   **答案**：爆音修复通常只涉及极短时间（几毫秒）但全频段的修改。垂直堆叠让模型能直接上下对比同一微秒内的像素变化（X轴是对齐的），更容易定位那条“垂直红线”是如何被擦除的。
</details>

### 挑战题 (50%) —— 工程实战

**Q4. 多步思维链 (CoT) 设计**
*   **场景**：你要处理一段包含“咳嗽声”的演讲录音。直接生成修复后的图往往会导致咳嗽位置的人声也变得模糊。
*   **任务**：设计一个 2 步走的 Visual Prompt 流程来提高精准度。
<details>
<summary><b>答案与解析</b></summary>
*   **答案**：
    *   **Step 1 (Detection)**: Prompt 模型输出一张 **Mask 图**（黑底白块），只标出咳嗽声发生的时间和频率区域。
    *   **Step 2 (Inpainting)**: 将 [原图] 和 [Mask 图] 同时作为输入给模型（或者传统 Inpainting 算法），指令为：“仅利用周围的纹理信息，重绘 Mask 覆盖的白色区域，保持其他黑色区域像素不变。”
    *   **优势**：将“找问题”和“修问题”解耦，避免了模型“乱修”。
</details>

**Q5. 跨模态对齐陷阱**
*   **场景**：你想做一个“文字描述控制滤波器”的功能（例如输入文本 "Low pass at 500Hz"）。你给出的 Few-shot 示例是：
    *   Text: "High pass at 1kHz" -> Image pair showing low end removal.
    *   Text: "Low pass at 2kHz" -> Image pair showing high end removal.
*   **问题**：当你输入 "Band pass between 500Hz and 2kHz" 时，模型输出了一张全黑的图。可能的原因是什么？提示：想想坐标轴。
<details>
<summary><b>答案与解析</b></summary>
*   **答案**：模型可能没有理解图像 Y 轴像素高度与 Hz 数值的线性/对数对应关系。它可能只是在模仿“切掉一块”这个动作，但不知道切哪里。
*   **解决**：必须在频谱图的 Y 轴左侧显式画上 **刻度标签 (0, 1k, 5k, 10k)**，或者在 Prompt 中明确定义：“图像高度 H，底部为 0Hz，顶部为 Nyquist。500Hz 对应 Y=50px...”。让视觉位置与文本数值建立硬连接。
</details>

**Q6. 风格漂移调试**
*   **场景**：你在做“电话音特效”。处理后的音频确实像电话音，但原来的说话人是男的，输出听起来像唐老鸭（Formant Shift）。
*   **任务**：这在频谱图上对应什么视觉错误？你应该在 Prompt 的负例（Negative Constraint）中强调什么？
<details>
<summary><b>答案与解析</b></summary>
*   **视觉错误**：频谱图上的**水平条纹（谐波结构）**整体向上平移了，或者条纹之间的间距变宽了。
*   **解决**：在 Prompt 中强调：“Preserve the exact vertical position and spacing of the horizontal harmonic lines. Only attenuate the brightness of the high and low frequency regions.”（保持谐波线的垂直位置和间距不变，只改变亮度）。
</details>

---

## 5. 常见陷阱与错误 (Gotchas)

### 5.1 颜色映射灾难 (The Colormap Trap)
*   **现象**：Few-shot 示例用的是 `Magma` (黑-紫-橙-白)，但推理时的 Target 图片是用 `Inferno` (黑-紫-红-黄) 生成的。
*   **后果**：模型会把颜色差异误认为是特征差异。例如，它可能认为 `Inferno` 中的黄色是 `Magma` 中的橙色（代表较低能量），导致输出能量级别完全错误的音频。
*   **Rule**：**强制统一管线**。在 Prompt 构建脚本中，必须硬编码 STFT 参数和 Matplotlib 的 `cmap` 参数，严禁混用不同来源的截图。

### 5.2 归一化不一致 (Normalization Mismatch)
*   **现象**：示例图片的噪底（背景黑色部分）是纯黑（-80dB），但目标图片的噪底是深灰（-60dB）。
*   **后果**：模型会试图把深灰修成纯黑，导致不仅去除了噪音，还可能把原本安静环境下的微弱细节（如混响尾音）也“切断”了，造成听感上的“门控效应”（Gating artifact）。
*   **Rule**：所有输入图片必须经过**统一的动态范围压缩（如 Clip 到 -80dB ~ 0dB）**。不要直接把未归一化的 float32 频谱转成图片。

### 5.3 忽视了图片的宽高比 (Aspect Ratio Distortion)
*   **现象**：为了适应 LLM 的输入尺寸（如 512x512），直接把一张长方形的频谱图（如 10秒长）挤压成正方形。
*   **后果**：频谱图中的“斜率”（如滑音、共振峰变化）发生了几何形变。模型学到的“45度斜线代表滑音”的规律失效了。
*   **Rule**：**Crop (裁剪) 优于 Resize (缩放)**。将长音频切成多个固定时长的 Patch（如 2秒一个 Patch）进行处理，最后再拼回去。

### 5.4 Token 消耗与成本
*   **现象**：把 5 分钟的音频频谱一次性塞给 GPT-4o。
*   **后果**：不仅 Token 费用爆炸，而且由于图片被极度压缩，高频细节全部丢失。
*   **Rule**：Few-shot 仅用于**演示**（比如展示 3 个 2秒的片段）。实际处理时，应使用滑动窗口（Sliding Window）策略，分块调用 API。
