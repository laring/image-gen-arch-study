# 阶段 2（W3–W4）：MMDiT — Stable Diffusion 3 / 3.5 与 FLUX.1

- **核心定位**：代表目前开源界**极致画质、复杂文字渲染与多物空间对齐**的巅峰方向（原文档架构 1）。
- **算力需求**：8–16GB VRAM 可做模块级单元测试 + NF4/GGUF 量化与 CPU Offload 推理。
- **关联实验**：`experiments/labs/s02_mmdit_probe/`、`exp_02`

---

## 一、阶段目标

1. 理解为什么 **SD3/3.5** 与 **FLUX.1** 摒弃了传统 Cross-Attention，改用独立权重双流 + Joint Self-Attention 的 **MMDiT**。
2. 掌握 **CLIP + T5-XXL 双文本编码器融合**、**`QK-Norm`**、**Multi-axis 2D-RoPE** 与 **分辨率感知 Timestep Shifting**。
3. 拆解 FLUX.1（12B）「**19 层 DoubleStream + 38 层 SingleStream**」混合架构的算力分配智慧，并在本地量化跑通推理与 Attention 可视化。

---

## 二、必读论文与开源源码

### 论文
- *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3)* — Esser et al.

### 开源仓库与精读文件
- `black-forest-labs/flux`
  - `src/flux/model.py`：`Flux` 主干（`double_blocks` + `single_blocks` 串联）
  - `src/flux/modules/layers.py`：`DoubleStreamBlock`、`SingleStreamBlock`、`QKNorm`、`EmbedND`、`Modulation`
  - `src/flux/modules/math.py`：`rope`、`apply_rope`
- `huggingface/diffusers`
  - `SD3Transformer2DModel`（对照纯双流设计）
  - `FluxTransformer2DModel`（对照 Diffusers 工程实现）

---

## 三、核心数学与架构拆解

### 1. 双文本编码器融合策略
- **CLIP-L（及 SD3 中的 CLIP-G）**：提取全局摘要向量（Pooled Embedding），与时间步 Embedding 相加，注入各层 `adaLN` 调制层。
- **T5-XXL**：提取细粒度词级序列 Token（长文本理解与文字拼写能力的核心来源），作为文本流进入 Joint Self-Attention 与图像 Patch Token 深度双向交互。

### 2. 纯双流（SD3）vs 双流+单流混合（FLUX.1）
- **双流块（DoubleStreamBlock）**：文本与图像各自维护独立的 QKV、MLP 和调制参数，只在 Attention 阶段拼接 `[txt_q; img_q]`、`[txt_k; img_k]`、`[txt_v; img_v]` 做双向交互。
- **单流块（SingleStreamBlock）**：在模态已经充分对齐的深层，将文本与图像 Token 拼成一条序列共享投影与并行 Attention+MLP 权重，大幅提升参数效率。

### 3. 关键稳定性与外推技巧
- **`QK-Norm`**：在点积注意力前对 Q 和 K 做 RMSNorm，避免高分辨率训练下注意力 logits 爆炸导致熵塌缩。
- **Multi-axis 2D-RoPE**：把 `head_dim` 拆分为多轴分别编码 `(batch/modal, row, col)` 位置信息，天然支持任意宽高比与分辨率外推。
- **Resolution-dependent Shift**：分辨率越高、像素冗余越大，相同 $t$ 下信噪比下降更慢，因此需要对采样时间步施加非线性偏移：

$$t' = \frac{\alpha t}{1 + (\alpha - 1)t}$$

- **Guidance Distillation**：FLUX.1-dev / schnell 将 Classifier-Free Guidance 的双倍前向蒸馏进网络（直接输入 `guidance_scale` 向量），推理只需 1 倍前向。

---

## 四、源码精读 Checklist

- [ ] 逐行追踪 `DoubleStreamBlock.forward` 中图像流与文本流各自的 shape、norm、modulation、attention 拼接与拆分。
- [ ] 逐行追踪 `SingleStreamBlock.forward` 中并行线性层（`linear1` 融合 QKV + MLP hidden）的设计用意。
- [ ] 验证 `EmbedND` + `apply_rope` 如何处理文本 Token 位置 `(0, 0, 0)` 与图像 Token 坐标 `(0, y, x)`。
- [ ] 比较 SD3.5 与 FLUX.1 在文本编码器、VAE 通道数（均为 16ch）、调制参数设计上的异同。
- [ ] 确认 `FLUX.1-schnell` 为何只需 1–4 步出图（Time/Guidance Distillation）。

---

## 五、8–16GB 实验任务书与验收标准

### 实验 `exp_02`：模块级 Tensor 单测 + 本地量化推理 Attention 可视化
1. 在 `experiments/labs/s02_mmdit_probe/` 独立抽离小尺寸版 `DoubleStreamBlock`、`SingleStreamBlock` 和 `rope`，打印完整前向与反向 Tensor Shape 与参数量分布。
2. 在本地 8–16GB VRAM 使用 **NF4 量化**（`BitsAndBytesConfig(load_in_4bit=True)`）或 GGUF + **Sequential CPU Offload** 跑通 `FLUX.1-schnell`（或 `SD3.5-Medium`）推理（含复杂英文文字渲染 Prompt，如霓虹招牌 `"OPEN AI LAB"`）。
3. 通过 PyTorch Forward Hook 挂载到某一双流层，提取特定文本 Token（例如 `"cat"` 或招牌文字）对图像 Patch 的注意力权重并可视化为热力图。
4. 实测记录峰值显存、推理总耗时及对比图至 `experiments/reports/exp_02_mmdit_flux.md`。

### 验收标准
- [ ] 画出 FLUX.1 双流 → 单流完整 Tensor Shape 流转图。
- [ ] 成功在本地 8–16GB 显存跑通至少 1 次 MMDiT 模型文字渲染推理并记录峰值显存。
- [ ] 产出 1 张图文 Cross-Modal Attention 热力图。

---

## 六、提炼至优化路线图的思考题

1. 如果把 12B FLUX 的前段双流和后段单流做参数量拆分，双流与单流各自的占比和显存大头（T5-XXL 还是 Transformer 权重还是激活值）分别是多少？
2. NF4 量化 + CPU Offload 在本地能跑通 12B 推理，但为什么单卡仍难以直接用于微调？这引出了阶段 3 的什么需求？（**衔接 Sana 与 32× 压缩！**）

---

## 七、个人笔记与踩坑记录

- _[在此记录你的推导笔记、张量维度疑惑、量化/Offload 报错与解决经验]_
