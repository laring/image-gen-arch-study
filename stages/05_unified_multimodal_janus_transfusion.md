# 阶段 5（W9–W10）：统一多模态自回归与混合架构 — Janus-Pro & Show-o / Transfusion

- **核心定位**：跨入「用 LLM 的方式画画与看图」的统一多模态前沿，覆盖离散自回归与连续扩散混合两条路线（原文档架构 2）。
- **算力需求**：8–16GB VRAM（**`Janus-Pro-1B` FP16 仅需 ~3–4GB VRAM**，单卡极度友好）。
- **关联实验**：`experiments/labs/s05_vq_janus_omni/`、`exp_05a` / `exp_05b`

---

## 一、阶段目标

1. 彻底理解离散视觉分词器（**VQ-VAE / VQGAN**）的量化、STE 梯度直通、Commitment Loss 与 **码本坍缩（Codebook Collapse）** 修复策略。
2. 剖析 **DeepSeek Janus-Pro** 的 **解耦视觉编码（Decoupled Visual Encoding）**，亲手跑通同一模型权重的「看图问答」与「文生图」双通路并打断点追踪源码。
3. 理解 **Show-o / Transfusion** 的「文本 Causal + 图像 Bidirectional」混合注意力（**Omni-Attention Mask**）与混合训练目标。

---

## 二、必读论文与开源源码

### 论文
- *Neural Discrete Representation Learning (VQ-VAE)* — van den Oord et al.
- *Taming Transformers for High-Resolution Image Synthesis (VQGAN)* — Esser et al.
- *Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation* & *Janus-Pro* — DeepSeek
- *Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model* — Zhou et al.
- *Show-o: One Single Transformer To Unify Multimodal Understanding and Generation* — Xie et al.

### 开源仓库与精读文件
- `deepseek-ai/Janus`
  - `janus/models/modeling_vlm.py`：`MultiModalityCausalLM`、`prepare_inputs_embeds`、`prepare_gen_img_embeds`
  - `janus/models/vq_model.py`：生成路径离散视觉分词器（VQ Tokenizer）
  - 推理示例脚本：对照理解通路与生成通路的切换逻辑
- `showlab/Show-o`：重点关注 Omni-Attention Mask 构造与混合 Loss 定义

---

## 三、核心数学与架构拆解

### 1. VQ-VAE 核心目标与码本坍缩
设编码器输出 $z_e(x)$，最近邻查表量化为 $z_q(x) = e_k$，总损失包含重建项、码本更新项与承诺项：

$$\mathcal{L} = \mathcal{L}_{\text{rec}}(x, \hat{x}) + \| \text{sg}[z_e(x)] - e_k \|_2^2 + \beta \| z_e(x) - \text{sg}[e_k] \|_2^2$$

其中 `sg[·]` 为 stop-gradient；反向传播通过 **Straight-Through Estimator (STE)** 直接把梯度从解码器输入拷贝到编码器输出。  
码本利用率常用 **Perplexity（困惑度）** 衡量：$P = \exp\big(-\sum_k p_k \log p_k\big)$，越接近码本大小 $K$ 说明码本利用越充分；发生码本坍缩时 $P$ 会骤降至个位数。

### 2. Janus-Pro 的解耦视觉编码直觉
- **视觉理解（VQA）**：需要高层语义抽象、过滤冗余高频纹理 → 走 **SigLIP 编码器** + Understanding Aligner。
- **视觉生成（T2I）**：需要像素级空间局部细节与高频重建 → 走 **VQ Tokenizer** + Generation Embed/Head。
- **统一主干**：两者映射到同一维度后送入**同一个自回归 Transformer（LLM Backbone）**，避免同一套视觉编码器在两种相互冲突的梯度目标下彼此拉扯。

### 3. Show-o / Transfusion 的混合范式
在同一个交错图文序列中：
- **文本 Token**：使用 **Causal Attention Mask**（仅看左侧）+ 交叉熵 Loss（Next-Token Prediction）。
- **图像 Patch/Token**：图像块内部使用 **Bidirectional Attention Mask**（整图互看，且能看之前所有上下文）+ 连续 Diffusion/Flow Matching Loss（Transfusion）或离散 Mask Token Prediction（Show-o）。

---

## 四、源码精读 Checklist

- [ ] 在 `modeling_vlm.py` 中追踪理解通路（SigLIP → `aligner` → LLM → `lm_head`）与生成通路（Prompt → LLM → `gen_head` → VQ Decode）的维度变化。
- [ ] 确认 Janus-Pro 生成图像时如何对文本 Prompt 使用 **Classifier-Free Guidance**（Batch 维度拼接条件与空条件 logits）。
- [ ] 检查 VQ-VAE 中码本查表距离计算、L2 归一化或 EMA 更新的实现细节。
- [ ] 梳理 `Show-o` 与 `Transfusion` 最本质的区别（图像分支是**离散掩码预测**还是**连续去噪**？）。

---

## 五、8–16GB 实验任务书与验收标准

### 实验 `exp_05a`：手写极简 VQ-VAE 复现并修复码本坍缩
- 在 `experiments/labs/s05_vq_janus_omni/` 编写约 150 行极简 VQ-VAE（MNIST / CIFAR-10），记录训练过程 **活跃码本比例** 与 **Perplexity** 曲线。
- 先故意制造一次码本坍缩（如较高学习率、普通 gradient 更新、无重置），再应用 **EMA 码本更新 + 死码本随机重置**（或调整 $\beta$）修复并对比曲线与重建图。

### 实验 `exp_05b`：本地 `Janus-Pro-1B` 双通路实测 + Omni-Attention Mask 单测
- 在本地 8–16GB VRAM 以 FP16 加载 **`deepseek-ai/Janus-Pro-1B`**（~3–4GB VRAM），用同一模型实例分别完成一次「看图问答」与一次「文生图」，记录两条通路的峰值显存、耗时与内部张量维度。
- 编写一个支持多段文本与多张图像交错的 **Transfusion 风格 Omni-Attention Mask 生成器**，输出可视化 Mask 矩阵热力图并通过单元测试（验证文本严格因果、同图内双向可见、跨段历史可见且不可偷看未来）。

### 验收标准
- [ ] 产出 1 张 VQ-VAE 码本坍缩 vs 修复后的 Perplexity 曲线图。
- [ ] 本地成功跑通 `Janus-Pro-1B` VQA + T2I 双通路。
- [ ] Omni-Attention Mask 通过单测并保存 1 张清晰的二维 Mask 可视化矩阵图。

---

## 六、提炼至优化路线图的思考题

1. 对比纯扩散路线（FLUX/Sana）与统一自回归路线（Janus-Pro），为什么目前高画质精细生图领域仍以连续扩散为主？统一模型的真正壁垒与优势是什么？
2. 如果要设计一个既能聊天又能画高画质图的轻量系统，你会更倾向 **Janus-Pro 解耦 AR**、**Transfusion 混合模型**，还是 **LLM + 外部 Sana/FLUX 工具调用**？理由是什么？

---

## 七、个人笔记与踩坑记录

- _[在此记录你的推导笔记、Perplexity 观察、`Janus-Pro` 断点输出与报错经验]_
