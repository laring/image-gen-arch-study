# 开源图像生成模型架构完整学习指南与优化路线

> **文档状态**：🚧 活文档（Living Document）— 随 W1–W12 学习与实验推进逐步成稿，预计第 12 周发布 `v1.0`。  
> **读者定位**：熟悉 PyTorch 与 Transformer，希望从零吃透现代开源文生图 / 多模態生成架构并在单张 8–16GB 消费级 GPU 上做实验的开发者与研究者。

---

## 全书目录与汇聚进度

- [ ] 第 1 章：范式演进总览 — 从 U-Net 到 DiT 与统一多模态
- [ ] 第 2 章：基石篇 — `DiT` 与 `Flow Matching` / `Rectified Flow`
- [ ] 第 3 章：画质巅峰篇 — `MMDiT`（`SD3/3.5` 与 `FLUX.1`）
- [ ] 第 4 章：效率巅峰篇 — `PixArt-α/Σ` 与 `NVIDIA Sana`（`DC-AE` + `Linear Attention`）
- [ ] 第 5 章：可控生态篇 — `ControlNet` / `T2I-Adapter` / `IP-Adapter` 与 DiT 演进
- [ ] 第 6 章：多模态统一篇 — `VQ-VAE`、`Janus-Pro` 与 `Show-o` / `Transfusion`
- [ ] 第 7 章：全景对比矩阵与工程选型决策树
- [ ] 第 8 章：五维优化路线图与 8–16GB 消费级 GPU 实战手册
- [ ] 第 9 章：Capstone 综合案例与延伸阅读

---

## 第 1 章：范式演进总览

> **素材来源**：[README.md](../README.md)、[STUDY_PLAN.md](../STUDY_PLAN.md)

### 1.1 为什么现代开源生图模型集体告别纯卷积 U-Net？
- _[W2 完成后补充：感受野、Scaling Law、多模态 Token 统一表达]_

### 1.2 四大主流开源架构全景地图
- _[直接精简引用 [ARCHITECTURE_MATRIX.md](../ARCHITECTURE_MATRIX.md) 核心结论]_

---

## 第 2 章：基石篇 — DiT 与 Flow Matching

> **素材来源**：[stages/01_dit_and_flow_matching.md](../stages/01_dit_and_flow_matching.md)、`exp_01`

### 2.1 `Patchify`、`TimestepEmbedder` 与 `adaLN-Zero`
- _[待补：关键代码切片 + 零初始化稳定性分析]_

### 2.2 从 DDPM 到 Rectified Flow 的数学直觉
- _[待补：线性插值路径、速度场回归、logit-normal 时间步采样、Euler/Heun ODE]_

### 2.3 实验复盘：`MiniDiT` 训练与 `adaLN-Zero` 消融曲线
- _[待嵌入 `experiments/assets/exp_01_*.png`]_

---

## 第 3 章：画质巅峰篇 — MMDiT（SD3/3.5 与 FLUX.1）

> **素材来源**：[stages/02_mmdit_sd3_flux.md](../stages/02_mmdit_sd3_flux.md)、`exp_02`

### 3.1 为什么需要双文本编码器（CLIP + T5-XXL）？
- _[待补]_

### 3.2 纯双流（SD3）vs 双流+单流混合（FLUX.1）
- _[待补：Tensor Shape 流转图 + 参数分配逻辑]_

### 3.3 高分辨率稳定性利器：`QK-Norm`、`2D-RoPE` 与 Shift 调度
- _[待补]_

### 3.4 本地 8–16GB 推理实测与 Attention 热力图洞察
- _[待补]_

---

## 第 4 章：效率巅峰篇 — PixArt-α/Σ 与 NVIDIA Sana

> **素材来源**：[stages/03_efficient_dit_pixart_sana.md](../stages/03_efficient_dit_pixart_sana.md)、`exp_03`

### 4.1 `adaLN-single` 与低成本预训练策略（PixArt）
- _[待补]_

### 4.2 `DC-AE` 32× 深度压缩 vs 8× VAE 实测对比
- _[待补：Latent 尺寸、PSNR、高频与文字保真边界]_

### 4.3 `ReLU Linear Attention` + `Mix-FFN` 原理与 Benchmark 曲线
- _[待补]_

### 4.4 `Sana-0.6B` 单卡 8–16GB LoRA 微调实战总结
- _[待补]_

---

## 第 5 章：可控生态篇 — ControlNet / T2I-Adapter / IP-Adapter

> **素材来源**：[stages/04_conditional_control_adapters.md](../stages/04_conditional_control_adapters.md)、`exp_04`

### 5.1 保护预训练分布的艺术：`Zero Convolution` 与 `ControlNet`
- _[待补]_

### 5.2 轻量化与解耦注入：`T2I-Adapter` 与 `IP-Adapter`
- _[待补：Decoupled Cross-Attention 公式与权重平衡]_

### 5.3 从 U-Net 到 DiT 时代的统一条件控制演进
- _[待补：Token Concat、OminiControl 与 FLUX-ControlNet]_

---

## 第 6 章：多模态统一篇 — VQ-VAE、Janus-Pro 与 Show-o / Transfusion

> **素材来源**：[stages/05_unified_multimodal_janus_transfusion.md](../stages/05_unified_multimodal_janus_transfusion.md)、`exp_05`

### 6.1 离散视觉分词与码本坍缩修复实战
- _[待补：STE、Commitment Loss、Perplexity 监控与修复曲线]_

### 6.2 解耦编码的胜利：`Janus-Pro` 源码双通路剖析
- _[待补：SigLIP 理解通路 vs VQ 生成通路]_

### 6.3 离散 + 连续混合架构：`Show-o` / `Transfusion` 与 Omni-Attention Mask
- _[待补]_

---

## 第 7 章：全景对比矩阵与选型决策树

> **素材来源**：[ARCHITECTURE_MATRIX.md](../ARCHITECTURE_MATRIX.md)

- _[W12 汇总最终版全景对比表、本地实测性能雷达与决策树]_

---

## 第 8 章：五维优化路线图与 8–16GB 消费级 GPU 实战手册

> **素材来源**：[OPTIMIZATION_ROADMAP.md](../OPTIMIZATION_ROADMAP.md)、[experiments/README.md](../experiments/README.md)

- _[W12 汇总五维优化收益实测总表、踩坑 Top 10 与显存优化黄金法则]_

---

## 第 9 章：Capstone 综合案例与延伸阅读

> **素材来源**：[stages/06_capstone_and_review.md](../stages/06_capstone_and_review.md)、`exp_06`

- **选定课题**：_[A / B / C]_
- **核心结论与复现链接**：_[待补]_
- **推荐后续追踪方向**：_[例如：Video DiT、多步蒸馏 LCM/DMD/Flow-DPO、原生多模态连续 Token]_
