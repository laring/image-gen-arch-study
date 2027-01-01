# 12 周开源图像生成模型架构详细学习计划

> **目标人群**：已熟悉 PyTorch 与 Transformer，了解基本 DDPM 与 VAE 概念  
> **硬件基准**：单张 8–16GB VRAM 消费级 GPU  
> **时间预算**：10–12 周，每周 8–12 小时（弹性可压缩至 10 周或延展至 14 周）

---

## 一、学习顺序与设计原则

遵循「**先极简主干 → 再画质/效率双巅峰对比 → 再补齐控制生态 → 最后跨入统一多模态 → 最终沉淀优化路线与指南**」的平滑迁移路线：

1. 先用极简的 `facebookresearch/DiT` 打通「图像 Token 化 + 条件调制 + 连续流匹配」底层直觉。
2. 将代表「**极致画质**」的 **SD3 / FLUX.1（MMDiT）** 与代表「**极致效率**」的 **PixArt / NVIDIA Sana（32x DC-AE + Linear Attention）** 紧邻对比，迅速建立算力与效果权衡视野。
3. 掌握工业界刚需的 **条件控制与适配器**（ControlNet / T2I-Adapter / IP-Adapter 及 DiT 演进）。
4. 进阶到跨范式的 **统一多模态自回归与混合架构**（Janus-Pro / Show-o / Transfusion），打通 LLM 与视觉生成。
5. 最终通过 Capstone 与横向复盘，形成属于自己的 [OPTIMIZATION_ROADMAP.md](./OPTIMIZATION_ROADMAP.md) 与 [guide/COMPLETE_GUIDE.md](./guide/COMPLETE_GUIDE.md)。

### 每周时间分配建议（以 10 小时为例）

| 板块 | 建议时长 | 产出物 |
| :--- | :---: | :--- |
| 论文精读与数学推导 | 2.5 h | `stages/*.md` 核心笔记与公式推导 |
| 开源源码精读与 Tensor 追踪 | 2.5 h | 类/函数调用链与 Shape 图 |
| 本地 8–16GB 轻量实验 | 4.0 h | `experiments/labs/` 脚本 + `reports/` 实验报告 |
| 周报归档与优化路线提炼 | 1.0 h | `logs/week_XX.md` + 更新 Matrix / Roadmap |

---

## 二、W1–W12 分周详细日程

### 阶段 1：DiT 基石与 Flow Matching 数学跃迁（W1–W2）

详见手册：[stages/01_dit_and_flow_matching.md](./stages/01_dit_and_flow_matching.md)

| 周次 | 核心主题 | 阅读与源码重点 | 动手实验与验收标准 |
| :---: | :--- | :--- | :--- |
| **W1** | 基础 DiT 架构拆解 | 论文 *Scalable Diffusion Models with Transformers (DiT)*；精读 `facebookresearch/DiT/models.py`（`PatchEmbed`、`TimestepEmbedder`、`LabelEmbedder`、`DiTBlock`、`adaLN-Zero`、`FinalLayer`、`unpatchify`） | 用约 200–300 行 PyTorch 搭出 `MiniDiT` 骨架，通过前向 Shape 单元测试；画出完整数据流图 |
| **W2** | Flow Matching / Rectified Flow | 论文 *Flow Matching for Generative Modeling*、*Flow Straight and Fast*；对比 DDPM 噪声预测与 $x_t = (1-t)x_0 + t\epsilon$ 速度场 $v_\theta(x_t,t)$、logit-normal 时间步采样、Euler / Heun ODE | 在 MNIST 或 CIFAR-10 上训练 `MiniDiT + RectifiedFlow`（< 4GB VRAM）至可辨认生成；完成 **`adaLN-Zero` 开启 vs 关闭零初始化** 的 Loss 收敛消融 |

---

### 阶段 2：MMDiT — Stable Diffusion 3 / 3.5 与 FLUX.1（W3–W4）

详见手册：[stages/02_mmdit_sd3_flux.md](./stages/02_mmdit_sd3_flux.md)

| 周次 | 核心主题 | 阅读与源码重点 | 动手实验与验收标准 |
| :---: | :--- | :--- | :--- |
| **W3** | SD3 / 3.5 纯双流 MMDiT | 论文 *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3)*；精读 `diffusers` 的 `SD3Transformer2DModel`：CLIP + T5-XXL 双文本编码器融合、独立 QKV/MLP、Joint Attention、`QK-Norm`、分辨率感知 Timestep Shifting | 独立剥离双流 Block 跑 Tensor Shape 与梯度反向单元测试；整理 `CLIP pooled` 与 `T5 sequence` 各自注入位置的对照表 |
| **W4** | FLUX.1 混合架构 (12B) | 精读 `black-forest-labs/flux`（`src/flux/model.py`、`modules/layers.py`、`modules/math.py`）：19 层 `DoubleStreamBlock` + 38 层 `SingleStreamBlock` 算力分配、Multi-axis 2D-RoPE、Guidance Distillation（CFG 蒸馏） | 本地 8–16GB VRAM 用 NF4 / GGUF + Sequential CPU Offload 跑通 `FLUX.1-schnell` 或 `SD3.5-Medium` 推理；挂载 Forward Hook 导出图文 Attention 热力图 |

---

### 阶段 3：高效压缩与单流 DiT — PixArt-α/Σ 与 NVIDIA Sana（W5–W6）

详见手册：[stages/03_efficient_dit_pixart_sana.md](./stages/03_efficient_dit_pixart_sana.md)

| 周次 | 核心主题 | 阅读与源码重点 | 动手实验与验收标准 |
| :---: | :--- | :--- | :--- |
| **W5** | PixArt 优化与 DC-AE 32x 压缩 | 论文 *PixArt-α/Σ* 与 *Deep Compression Autoencoder (DC-AE)*；精读 `PixArt-alpha/PixArt-sigma` 的 `adaLN-single`（共享全局调制 + 逐层偏移）、渐进高分辨率与重标注管线；DC-AE Residual Autoencoding | 对比测试标准 8x SD-VAE 与 32x DC-AE 在同一组文字/高频纹理图上的 Latent 尺寸、编码耗时与重建 PSNR/视觉放大差异 |
| **W6** | NVIDIA Sana 线性注意力与本地微调 | 论文 *SANA*；精读 `NVlabs/Sana`：ReLU Linear Attention（结合律将 $O(N^2)$ 降至 $O(N)$）、`Mix-FFN`（$3\times 3$ Depthwise Conv 局部补偿）、Gemma-2-2B 文本编码器与 Flow-DPM-Solver | 编写 Benchmark 脚本测 SeqLen 256→4096 下 SDPA/FlashAttn vs ReLU Linear Attn 峰值显存与延迟；在本地 8–16GB GPU 对 **`Sana-0.6B`** 跑通 20–50 张图轻量 LoRA 微调 |

---

### 阶段 4：条件控制与适配器 — ControlNet / T2I-Adapter / IP-Adapter（W7–W8）

详见手册：[stages/04_conditional_control_adapters.md](./stages/04_conditional_control_adapters.md)

| 周次 | 核心主题 | 阅读与源码重点 | 动手实验与验收标准 |
| :---: | :--- | :--- | :--- |
| **W7** | ControlNet 与 T2I-Adapter | 论文 *ControlNet* 与 *T2I-Adapter*；精读 `diffusers` 的 `ControlNetModel` 与 `T2IAdapter`：Locked/Trainable Copy、**Zero Convolution** 初始化与梯度传播推导、轻量外部特征金字塔权衡 | 在阶段 1 的 `MiniDiT` 上手写 Zero-Init Control 分支（如边缘/灰度引导），单元测试验证 **第 0 步输出与原模型最大误差 $< 10^{-6}$** |
| **W8** | IP-Adapter 与 DiT 时代控制演进 | 论文 *IP-Adapter*；精读 `IPAdapterAttnProcessor` 的 Decoupled Cross-Attention；延伸阅读 `FluxControlNetModel` / OminiControl（Condition Token Concat 注入方式） | 在 `MiniDiT` 上补齐解耦交叉注意力模块；本地联合跑通 Canny/Depth ControlNet + IP-Adapter 管线，测试并记录不同 `scale` 组合的控制冲突与平衡 |

---

### 阶段 5：统一多模态自回归与混合架构 — Janus-Pro & Show-o / Transfusion（W9–W10）

详见手册：[stages/05_unified_multimodal_janus_transfusion.md](./stages/05_unified_multimodal_janus_transfusion.md)

| 周次 | 核心主题 | 阅读与源码重点 | 动手实验与验收标准 |
| :---: | :--- | :--- | :--- |
| **W9** | 离散视觉分词与 Janus-Pro | 论文 *VQ-VAE* / *VQGAN*、*Janus* & *Janus-Pro*；精读 `deepseek-ai/Janus`（`modeling_vlm.py`、`vq_model.py`）：STE、Commitment Loss、码本坍缩、SigLIP 理解通路与 VQ 生成通路解耦编码 | 手写约 150 行极简 VQ-VAE 监控 Codebook Perplexity，复现一次码本坍缩并用 EMA/死码本重置修复；本地跑通 **`Janus-Pro-1B`**（FP16 ~3–4GB）VQA 与 T2I 双通路 |
| **W10** | Show-o / Transfusion 混合范式 | 论文 *Transfusion*、*Show-o*；精读 `showlab/Show-o`：文本 Causal Attention + CE Loss 与图像 Bidirectional Attention + Diffusion/Flow（或 Mask Token）混合训练、Loss 平衡策略 | 编写并单元测试 Transfusion 风格 **Omni-Attention Mask 生成器**（支持多段文本与多张图像交错序列）；对比分析纯 AR 与 AR+Diffusion 优劣 |

---

### 阶段 6：全架构复盘、Capstone 实战与完整指南发布（W11–W12）

详见手册：[stages/06_capstone_and_review.md](./stages/06_capstone_and_review.md)

| 周次 | 核心主题 | 核心任务 | 交付物 |
| :---: | :--- | :--- | :--- |
| **W11** | Capstone 迷你综合课题（三选一） | **A（架构魔改）**：升级 `MiniDiT`（2D-RoPE + Linear Attn 或 Zero-Init Control）<br/>**B（高效微调）**：`Sana-0.6B` / 量化 FLUX 垂直风格 LoRA + 条件控制<br/>**C（多模态探针）**：`Janus-Pro-1B` 理解/生成双通路中间层表征分析 | `experiments/labs/capstone_*` + 实验报告 + 对比图集 |
| **W12** | 优化路线定稿与完整指南成稿 | 汇总全部实测数据，补全 [ARCHITECTURE_MATRIX.md](./ARCHITECTURE_MATRIX.md)、定稿 [OPTIMIZATION_ROADMAP.md](./OPTIMIZATION_ROADMAP.md)，将 6 阶段精华整合入 [guide/COMPLETE_GUIDE.md](./guide/COMPLETE_GUIDE.md) | 完整可发布的 GitHub 学习指南仓库（建议打 `v1.0` Tag） |

---

## 三、阶段里程碑自检

- **第 2 周末**：能够脱稿画出 DiT + Flow Matching 的训练与采样伪代码，并解释清楚 `adaLN-Zero` 零初始化原因。
- **第 4 周末**：能够说清 SD3 双流、FLUX 双流+单流混合、CLIP+T5 融合以及 2D-RoPE 的设计动机。
- **第 6 周末**：手握 DC-AE vs 8x VAE 与 Linear Attn vs SDPA 的**本地实测数字**，且成功在消费级卡上微调过 `Sana-0.6B`。
- **第 8 周末**：理解 U-Net 时代与 DiT 时代条件控制的异同，并拥有可复用的 Zero-Init 与解耦注意力模块。
- **第 10 周末**：打通离散视觉 Tokenization 与统一多模态 LLM 双通路，能清晰区分 Janus-Pro、Show-o 与 Transfusion。
- **第 12 周末**：拥有一个内容扎实、有代码有实测数据的开源学习指南仓库。
