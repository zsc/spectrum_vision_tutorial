# Appendix C：工具清单与工作流积木 (Tool Checklist & Workflow Blocks)

## 1. 开篇：构建音频 Agent 的“手”与“眼”

在前面的章节中，我们将“频谱图”确立为音频编辑的视觉界面。然而，Vision-LLM 虽然拥有“大脑”去理解这些图像，却无法直接通过意念修改音频文件。它需要**工具（Tools）**。

如果把音频编辑比作 Photoshop 修图：
- **Vision-LLM/LLM** 是操作者，负责审美、决策和规划。
- **工具库** 是左侧的工具栏（选框、画笔、橡皮擦）和顶部的菜单栏（滤镜、调整）。
- **RAG** 是参考资料库和预设管理器（动作预设、LUTs、笔刷库）。

本附录将为你提供一份详尽的“军火库”，并将这些工具抽象为 Agent 协议中的 **Actions**。我们将工具分为四个层级：**基础几何层**、**分析感知层**、**神经生成层** 和 **DSP 效果层**。

---

## 2. 第一层：基础几何与 IO 层 (The Geometry Layer)
**定位：** 处理音频的“物理形态”。相当于图像处理中的裁剪（Crop）、缩放（Resize）、格式转换（Convert）和画布管理。这些工具必须是确定性的、零幻觉的。

| 工具/库 | 视觉映射 | 核心功能 (Agent Actions) | 典型应用场景 |
| :--- | :--- | :--- | :--- |
| **FFmpeg** | **Canvas Ops**<br>(画布操作) | `trim` (剪切时间)<br>`concat` (拼接)<br>`resample` (调整分辨率)<br>`mix` (图层混合) | 所有工作流的入口与出口。格式转码、统一采样率、声道合并、音视频分离。 |
| **SoX** | **Batch Process**<br>(批处理) | `norm` (归一化/自动色阶)<br>`silence_remove` (去透明像素)<br>`fade` (边缘羽化) | 快速清洗数据、去除首尾静音、调整音量、简单的格式规整。 |
| **Rubberband** | **Transform**<br>(变形工具) | `time_stretch` (拉伸宽度)<br>`pitch_shift` (垂直位移) | **关键工具**：在不改变音高的情况下改变时长（对齐 TTS 音频到原视频口型），或不改变时长改变音高。 |
| **Python (Librosa/Scipy)** | **Raw Pixel Access**<br>(像素级读写) | `load/save`<br>`compute_spec` (生成缩略图) | 将音频加载为 Numpy 数组，供模型读取；将处理后的数组写回 WAV 文件。 |

### Agent Action 示例：`AudioGeometryOp`
```json
{
  "name": "audio_geometry_op",
  "description": "Perform basic geometric operations: trim, pad, or resample.",
  "parameters": {
    "operation": {"type": "string", "enum": ["trim", "pad", "resample"]},
    "start_time": {"type": "number", "description": "Start time in seconds (for trim)"},
    "end_time": {"type": "number", "description": "End time in seconds"},
    "target_sr": {"type": "integer", "description": "Target sample rate (e.g., 44100)"}
  }
}
```

---

## 3. 第二层：分析与感知层 (The Analysis Layer)
**定位：** 充当 Agent 的“眼睛”和“传感器”。用于理解音频内容，建立坐标系，生成 Mask（选区）。

| 工具/模型 | 视觉映射 | 核心功能 (Agent Actions) | 深度解析 |
| :--- | :--- | :--- | :--- |
| **Whisper (OpenAI)**<br>**FunASR** | **OCR**<br>(文字识别) | `transcribe`<br>`timestamp_extraction` | 不仅转录文字，**最重要的是获取 word-level timestamps**。这是实现“编辑文字即编辑音频”的基础坐标系。 |
| **Montreal Forced Aligner (MFA)** | **Grid/Guides**<br>(参考线/网格) | `phoneme_alignment` | 比 Whisper 更精细，能获取“音素级”时间戳（如 /s/ 在哪一毫秒）。用于精细的口型同步和换字编辑。 |
| **PyAnnote / Diarization** | **Face Detection**<br>(人脸检测) | `speaker_diarization` | 区分“谁在说话”。输出：0-5s 是 Speaker A，5-10s 是 Speaker B。用于多说话人场景的分轨。 |
| **CREPE / Parselmouth** | **Skeleton**<br>(骨架提取) | `extract_pitch` (F0) | 提取音高曲线。相当于提取人物姿态骨架。用于由原来的说话语气驱动新的音色。 |
| **BeatNet / Madmom** | **Grid Snapping**<br>(对齐网格) | `detect_beats`<br>`detect_downbeats` | 提取音乐的 BPM 和小节线。用于音乐剪辑时自动吸附到拍子上（Snap to Grid）。 |

### Agent Action 示例：`GetContentLayout`
```json
{
  "name": "get_content_layout",
  "description": "Analyze audio to get temporal layout of words, speakers, or beats.",
  "parameters": {
    "type": {"type": "string", "enum": ["transcription", "diarization", "beat_grid"]},
    "return_format": {"type": "string", "enum": ["json_timestamps", "text_summary"]}
  }
}
```

---

## 4. 第三层：神经生成与修复层 (The Neural Layer)
**定位：** 处理复杂的、非线性的语义任务。相当于 Photoshop 的“智能对象”、“内容识别填充”和“神经滤镜”。

### 4.1 分离与提取 (Separation = Layer Unstacking)
*   **工具**: **Demucs (Hybrid Transformer)**, **Spleeter**, **MDX-Net**
*   **视觉映射**: 抠图 / 图层分离。
*   **Agent 用法**:
    *   *“把人声提出来修一下”* -> 调用 Demucs 得到 Vocals 和 Instrumental。
    *   *“去掉鼓声”* -> 提取 Drums 轨并静音。
    *   **Gotcha**: 分离模型会引入相位失真，且很难完美复原。Agent 需知晓这一点，尽量避免不必要的分离。

### 4.2 语音合成与转换 (TTS/VC = Style Transfer)
*   **工具**: **XTTS / Tortoise (Few-shot TTS)**, **RVC (Retrieval-based Voice Conversion)**, **So-VITS-SVC**
*   **视觉映射**: 风格迁移 / DeepFake / 纹理合成。
*   **Agent 用法**:
    *   *“用他的声音念这句话”* -> 截取一段该用户的音频作为 Prompt -> XTTS 生成。
    *   *“把男声变女声”* -> RVC 推理（Pitch +12）。
    *   **关键 Action**: `CloneVoice` (输入参考音频 + 目标文本)。

### 4.3 修复与增强 (Restoration = Healing Brush)
*   **工具**: **VoiceFixer**, **HiFi-GAN**, **DeepFilterNet**, **AudioUNet (Super-res)**
*   **视觉映射**: 降噪 / 去模糊 / 超分辨率。
*   **Agent 用法**:
    *   *“去混响”* -> 消除房间反射（Dereverb）。
    *   *“老录音修复”* -> 联合降噪 + 频带扩展（补全高频）。

### 4.4 音乐/音效生成 (Generation = Txt2Img)
*   **工具**: **MusicGen (Meta)**, **AudioLDM**
*   **视觉映射**: 文生图。
*   **Agent 用法**:
    *   *“加一段悲伤的背景音乐”* -> MusicGen Prompting -> 自动 Loop 处理 -> 混音。

### Agent Action 示例：`NeuralEdit`
```json
{
  "name": "neural_edit",
  "description": "Apply AI-based transformation to audio.",
  "parameters": {
    "task": {"type": "string", "enum": ["separate", "restore", "voice_conversion", "inpainting"]},
    "model_id": {"type": "string", "description": "Specific model to use, e.g., 'demucs_v4'"},
    "params": {
      "type": "object",
      "properties": {
        "text_prompt": {"type": "string"},
        "reference_audio": {"type": "string", "description": "Path to reference audio for cloning"},
        "stems_to_save": {"type": "array", "items": {"type": "string"}}
      }
    }
  }
}
```

---

## 5. 第四层：DSP 效果器层 (The Adjustment Layer)
**定位：** 传统的信号处理模块。相当于“调整图层”（曲线、色阶、色彩平衡）。它们计算量小，可解释性强，是最后润色的关键。

| 效果器 (Effect) | 视觉映射 | 作用域 | 核心参数 (Agent 需要调节的 knobs) |
| :--- | :--- | :--- | :--- |
| **EQ (Equalizer)** | **Color Balance**<br>(色彩平衡/曲线) | 频域 | `low_gain`, `mid_gain`, `high_gain`, `cutoff_freq`。用于修正音色（如去除沉闷的低频）。 |
| **Compressor** | **Contrast/Levels**<br>(对比度/色阶) | 动态范围 | `threshold` (阈值), `ratio` (压缩比)。用于让声音更紧实，听起来更响亮。 |
| **Reverb** | **Glow/Blur**<br>(光晕/模糊) | 空间域 | `room_size`, `wet_mix`。用于增加空间感，或者掩盖拼接处的瑕疵（类似羽化）。 |
| **Limiter** | **Clipping Mask**<br>(限幅) | 动态范围 | `ceiling` (天花板)。防止波形超过 0dB 导致爆音（过曝）。 |
| **Gain/Fader** | **Opacity/Brightness**<br>(透明度/亮度) | 能量 | `db_change`。调节音量大小。 |

**工具实现推荐**: Python 中的 `pedalboard` (Spotify开源) 或 `pysox`。

---

## 6. RAG 策略：检索什么来辅助 Agent？

单纯给 Agent 工具是不够的，我们需要 RAG 来充当“经验丰富的录音师”。

### 6.1 检索“处理配方” (Recipe Retrieval)
用户说“我要电话音效”，Agent 不应该从零猜参数，而应该检索 JSON 配置。
*   **Query**: "Telephone voice effect settings"
*   **Retrieved Doc**:
    ```json
    {
      "effect_chain": [
        {"name": "highpass", "freq": 400},
        {"name": "lowpass", "freq": 3000},
        {"name": "distortion", "amount": 0.2},
        {"name": "mono", "value": true}
      ]
    }
    ```

### 6.2 检索“风格参考” (Style Reference)
用户说“像 90 年代磁带一样的质感”。
*   **Retrieval**: 从向量数据库中检索一段真实的磁带底噪（Noise Print）和频响曲线数据。
*   **Action**: 将底噪混合（Mix）进音频，并应用对应的 EQ 曲线。

### 6.3 检索“工具文档” (Doc Retrieval)
当 Agent 遇到复杂的 `ffmpeg` 报错时，检索 `ffmpeg` 的 `filter_complex` 语法文档进行自我修正。

---

## 7. 典型工作流积木 (Workflow Recipes)

我们将原子动作串联成典型的 Agent 任务流。

### 场景 A：基于文本的语音编辑 (The "Word Swapper")
> 目标：将音频中的“苹果”替换为“香蕉”，保持原说话人音色。

1.  **Analyze**: 调用 `Whisper` 获取全文本及时间戳。
2.  **Locate**: 在 JSON 中找到“苹果”对应的 `start=2.5s, end=3.1s`。
3.  **Synthesize**:
    *   提取 2.5s 前后的 10s 音频作为 `ref_audio`。
    *   调用 `XTTS` / `CloneVoice` 生成“香蕉”。
    *   检查生成时长，若不匹配，调用 `TimeStretch` 调整至 0.6s 左右。
4.  **Inpaint**:
    *   在 2.5s-3.1s 处挖空原音频。
    *   填入新音频。
    *   **关键一步**：在接缝处（2.5s 和 3.1s）应用 20ms 的 `CrossFade`（交叉淡入淡出），防止爆音。

### 场景 B：智能播客后期 (The "Podcast Engineer")
> 目标：清理噪点，并在有人说话时自动压低背景音乐（Ducking）。

1.  **Separate**: 使用 `Demucs` 分离人声轨（Vocals）和伴奏轨（Music，若有）。
2.  **Clean**: 对 Vocals 轨运行 `VoiceFixer` 或降噪器。
3.  **Gate**: 对 Vocals 轨应用 `SilenceRemoval` 或 Noise Gate，彻底静音非说话片段。
4.  **Mix & Duck**:
    *   加载背景音乐（BGM）。
    *   计算 Vocals 的 RMS 能量曲线（Sidechain 信号）。
    *   当 Vocals 能量 > 阈值时，将 BGM 音量降低 -10dB。
    *   混合两轨。
5.  **Master**: 应用 `Limiter` 确保输出不超过 -1dB。

---

## 8. 常见陷阱与调试 (Gotchas)

在工程化这些工具时，Agent 经常会踩坑，需要特别的 System Prompt 警告：

1.  **采样率地狱 (The Sample Rate mismatch)**
    *   **现象**: 音频变调（像花栗鼠或怪兽），或者时长对不上。
    *   **原因**: 把 44.1kHz 的音频直接拼接到 16kHz 的模型输出上。
    *   **规则**: **Always Resample First**. 所有输入 Agent 的音频，第一步必须统一转为 44.1kHz (或 24kHz/16kHz，视主模型而定)。

2.  **立体声与单声道 (Channels)**
    *   **现象**: 处理完少了一边耳朵，或者报错 `Shape mismatch`。
    *   **规则**: 明确工具是处理 Mono 还是 Stereo。很多 AI 模型只接受 Mono。必要时先 `Downmix`，处理完再尝试恢复立体声场。

3.  **幻觉时间戳 (Timestamp Hallucination)**
    *   **现象**: Whisper 说单词在 3.5s 结束，但实际上 3.6s 还有发音的尾巴，导致剪切时丢字。
    *   **规则**: **Padding is King**. 在所有的剪切操作中，自动向外扩展（Pad）50ms-100ms，以此作为安全余量。

4.  **显存溢出 (VRAM Management)**
    *   **现象**: `CUDA Out of Memory`.
    *   **规则**: Agent 必须实现**模型卸载**机制。用完 Whisper 立刻卸载到 CPU，再加载 MusicGen。不要同时把所有大模型常驻显存。

---

## 9. 练习题

### 基础题
1.  **工具匹配**: 想要去掉老电影录音中的电流声（宽带噪声）和突然的爆音（瞬态噪声），应该分别检索哪类工具？
    <details>
    <summary><em>提示</em></summary>
    分别对应频域统计去噪和时域瞬态抑制。
    </details>
    <details>
    <summary><em>答案</em></summary>
    电流声：Spectral Denoise / DeepFilterNet (AI降噪)；爆音：De-clicker / Transient Shaper。
    </details>

2.  **API 设计**: 设计一个 `SmartCrop` 的 Action，它的功能是“自动剪掉开头和结尾的静音，只保留有人声的部分”。请写出 JSON 参数定义。
    <details>
    <summary><em>答案</em></summary>
    ```json
    {
      "name": "smart_crop_silence",
      "parameters": {
        "audio_path": {"type": "string"},
        "threshold_db": {"type": "number", "default": -40, "description": "Silence threshold"},
        "min_silence_duration": {"type": "number", "default": 0.5, "description": "Min duration to consider as silence"},
        "padding": {"type": "number", "default": 0.1, "description": "Seconds to keep around the audio"}
      }
    }
    ```
    </details>

### 挑战题
3.  **工作流构建**: 许多“AI 翻唱”视频不仅换了音色，还把中文歌变成了英文版（或反之）。请构建这样一个 Agent 工作流的详细步骤，包括分离、翻译、对齐和合成。
    <details>
    <summary><em>提示</em></summary>
    涉及 Demucs (分离) -> Whisper (ASR) -> LLM (翻译) -> TTS (生成新语言) -> RVC (音色迁移回原歌手) -> Mix。难点在于时长对齐。
    </details>
    <details>
    <summary><em>答案思路</em></summary>
    1. **Demucs**: 分离人声(V)与伴奏(I)。
    2. **Whisper**: 转录 V 得到中文歌词 + 时间戳。
    3. **Translation**: LLM 将中文歌词翻译为英文，尽量匹配音节数。
    4. **TTS**: 生成英文人声（此时是 TTS 机器音）。
    5. **Time-Stretch**: 强行拉伸/压缩英文 TTS 片段，使其时长与原中文分句时长一致（关键！否则拍子对不上）。
    6. **RVC**: 用原 V 轨作为参考，将英文 TTS 的音色转换回原歌手音色。
    7. **Mix**: 将转换后的英文 V 与原伴奏 I 混合。
    </details>
