# 四大主流开源图像生成架构横向对比矩阵

> 本表覆盖调研文档中的 **4 大架构方向** 与 **9 个代表项目**，提供基础结构对比骨架。请在每个阶段学习完成后，结合源码精读与本地实验**修正、补充细节与个人批注**。

---

## 一、架构与技术特征全景对比

| 代表项目 | 所属架构方向 | 潜空间 / 压缩率 | 文本编码器 | 主干拓扑 (Backbone) | 注意力机制与位置编码 | 训练目标 | 条件控制主流方式 | 典型参数量 | 8–16GB 本地可行性 | 核心优势与主要权衡 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`facebookresearch/DiT`** | 基础 DiT (基石) | SD-VAE (8×) | 类别标签 (Class Embed) | 纯单流 DiT + `adaLN-Zero` | 标准 MHSA ($O(N^2)$) + 2D Sin-Cos | DDPM / VLB（可改 Flow） | 类别条件注入调制层 | 33M–675M (XL) | 极佳（MiniDiT < 4GB 训练） | 结构最简、极易读懂与魔改；无原生开放文本对齐 |
| **Stable Diffusion 3 / 3.5** | 1. MMDiT | 16ch VAE (8×) | CLIP-L + CLIP-G + T5-XXL | 纯双流 MMDiT（独立 QKV/MLP） | Joint Self-Attn ($O(N^2)$) + `QK-Norm` + 2D Pos Embed | Rectified Flow + Shift | ControlNet / LoRA / Token | 2B / 2.5B / 8B | 推理可行（量化+Offload） | 复杂文字渲染与多物空间对齐强；双流权重与 T5 显存开销大 |
| **FLUX.1** (`dev`/`schnell`) | 1. MMDiT | 16ch VAE (8×) | CLIP-L + T5-XXL | 19 双流 + 38 单流混合 MMDiT | Joint Attn + `QK-Norm` + Multi-axis 2D-RoPE | Flow Matching + Guidance Distillation | FLUX ControlNet / OminiControl / LoRA | ~12B | 推理可行（NF4/GGUF + Offload） | 开源生图画质与指令遵循标竿；12B 体重庞大，微调门槛高 |
| **PixArt-α / PixArt-Σ** | 3. 高效 DiT | SD-VAE / 增强 VAE (8×) | T5-XXL | 单流 Cross-Attn DiT + `adaLN-single` | Self-Attn + Cross-Attn + 2D Pos Embed | DDPM / EDM（渐进高分辨率） | Cross-Attn / ControlNet / LoRA | ~0.6B | 极佳（单卡可微调） | `adaLN-single` 显著省参、重标注降低预训练算力；极端文字渲染弱于 MMDiT |
| **NVIDIA Sana** | 3. 高效压缩 DiT | **DC-AE (32×)** | Gemma-2-2B (Decoder LLM) | 单流 Linear DiT + `Mix-FFN` | **ReLU Linear Attn ($O(N)$)** + 3×3 DWConv | Flow Matching + Flow-DPM-Solver | LoRA / ControlNet 适配 | 0.6B / 1.6B | 极佳（**0.6B 单卡 12GB 可 LoRA**） | 高分辨率/4K 极速、显存极低；高压缩比下极端细小文字/纹理需重点评估 |
| **ControlNet / T2I-Adapter** | 4. 条件控制 | 继承基座 Latent | 继承基座 | 编码器副本 + Zero-Conv / 轻量金字塔 | 继承基座 + 多尺度特征相加 | 冻结主干、仅训控制分支 | 边缘 / 深度 / 骨架 / 分割图 | ControlNet ~主干半量；T2I-Adapter ~数十M | 良好（依基座而定） | 空间构图控制精准、保护预训练分布；ControlNet 额外显存/延迟高于 T2I-Adapter |
| **IP-Adapter** | 4. 适配器注入 | 继承基座 Latent | 文本 + CLIP Image Encoder | 轻量投影 + 解耦注意力 | **Decoupled Cross-Attn**（独立 K/V） | 冻结主干、仅训图像投影与 K/V | 参考图风格 / 主体特征 | 数十M–百M级 | 极佳（推理开销极小） | 免微调风格/角色迁移灵活；与强空间 ControlNet 联用时需调权衡冲突 |
| **DeepSeek Janus-Pro** | 2. 统一多模态 AR | 理解 SigLIP + 生成 VQ (16×) | 内置 LLM Tokenizer | 解耦双视觉编码 + 统一 AR LLM | Causal Self-Attn + RoPE | Next-Token Prediction (CE) | 多模态图文交错 Prompt | 1B / 7B | 极佳（**1B FP16 仅 ~3–4GB**） | 统一看懂与生成、解耦缓解任务冲突；离散生成分辨率与精细纹理受限 |
| **Show-o / Transfusion** | 2. 混合多模态 | 离散 VQ / 连续 Latent | 内置 LLM Tokenizer | 单一统一 Transformer 混合主干 | **Omni-Attn**（文本 Causal + 图像 Bidirectional） | CE (文本) + Diffusion/Flow/Mask (图像) | 统一交错上下文 | 1.3B–8B | 小参数版推理可行 | 兼顾 LLM 离散推理与连续扩散画质；混合 Attention Mask 与 Loss 平衡复杂 |

---

## 二、核心设计维度速查（学习后补全）

- **为什么主流从 U-Net 转向 DiT/MMDiT？**
  - _[待阶段 1–2 学完后填写你的总结]_
- **纯双流（SD3）vs 双流+单流混合（FLUX）vs 单流 Linear（Sana）的算力分配差异？**
  - _[待阶段 2–3 学完后填写]_
- **理解与生成统一时，为什么 Janus-Pro 要解耦 SigLIP 与 VQ，而 Transfusion 要混合 Causal 与 Bidirectional？**
  - _[待阶段 5 学完后填写]_

---

## 三、本地实测基准台账（8–16GB GPU）

> 每次跑完本地推理、Benchmark 或微调实验，把**真实数据**填到这里，作为 [OPTIMIZATION_ROADMAP.md](./OPTIMIZATION_ROADMAP.md) 的量化依据。

| 实验编号 | 模型 / 配置 | 精度 / 量化 | 分辨率 / 步数 | 峰值显存 (GB) | 耗时 / 吞吐 | 主观画质 / 指标备注 | 关联报告 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| `exp_01` | `MiniDiT` + RectifiedFlow (CIFAR-10) | FP32 / AMP | 32×32 / 50 | _待填_ | _待填_ | _待填_ | _待链接_ |
| `exp_02` | `FLUX.1-schnell` / `SD3.5-Medium` | NF4 + Offload | 1024×1024 / 4 | _待填_ | _待填_ | _待填_ | _待链接_ |
| `exp_03a` | SD-VAE (8×) vs DC-AE (32×) 重建 | FP16 / BF16 | 1024×1024 / - | _待填_ | _待填_ | _PSNR / 文字细节待填_ | _待链接_ |
| `exp_03b` | SDPA vs ReLU Linear Attn | BF16 | Seq 256–4096 | _待填_ | _待填_ | _待填_ | _待链接_ |
| `exp_03c` | `Sana-0.6B` 轻量 LoRA 微调 | BF16 + GC | 512 / 1024 | _待填_ | _待填_ | _待填_ | _待链接_ |
| `exp_04` | ControlNet + IP-Adapter 联合推理 | FP16 | 512 / 1024 | _待填_ | _待填_ | _待填_ | _待链接_ |
| `exp_05` | `Janus-Pro-1B` VQA + T2I 双通路 | FP16 | 384×384 | _待填_ | _待填_ | _待填_ | _待链接_ |
| `exp_06` | Capstone 综合实验 | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待链接_ |
