（交流可以用英文，所有文档中文）

## 项目背景
通过把 audio 转成频谱图（spectrogram for 音乐/歌曲，mel spectrogram for speech）,我们可以把音频处理变成视觉处理。非常有趣的话题是，有很多视觉处理任务，不管是传统的（SR, Denoise，Outpainting, Inpainting，skeletonization（数学形态学），两图分离, image vectorization）等（再想一些），还是基于 vision LLM 的（few-shot，zero-shot，captioning, video 续写，image to video）等（再想一些），和 RAG / toolcall agent（DAW vs. photoshop 等）都可以因此能用到音频处理上（speech, song, music），如音频修复换字，做旧质感，few shot 克隆、按文字描述捏音色等（再想一些）。特别讨论 few-shot 带来的 prompt engineering 机会。以及图文混 pretrain 对音频 pretrain 的启发。 仔细思考两边的对应关系，然后输出一个以上主题的中文 markdown教程。

文件组织是 index.md + chapter1.md + ...
不写代码。
提供 rule-of-thumb。

## 章节结构要求
每个章节应包含：
1. **开篇段落**：简要介绍本章内容和学习目标
2. **文字论述**：以文字论述为主，适当配上ASCII 图说明。
3. **本章小结**：总结关键概念和公式
4. **练习题**：
   - 每章包含6-8道练习题
   - 50%基础题（帮助熟悉材料）
   - 50%挑战题（包括开放性思考题）
   - 每题提供提示（Hint）
   - 答案默认折叠，不包含代码
5. **常见陷阱与错误** (Gotchas)：每章包含该主题的常见错误和调试技巧
