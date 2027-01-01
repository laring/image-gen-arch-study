# 开源图像生成模型优化路线图（Optimization Roadmap）

> 本文件是整个 12 周学习的**核心结晶文档**：不只记录「有哪些架构」，更回答「**在画质、速度、显存、可控性与多模态统一之间，工程与算法分别是如何一步步优化的**」。  
> 随着每个阶段的源码阅读与本地实验推进，持续更新「实测收益台账」与「选型决策树」。

---

## 一、五维优化演进总览

```mermaid
flowchart TD
    Root["图像生成优化目标<br/>(画质 / 速度 / 显存 / 可控 / 多模态)"]
    Root --> T1["1. 潜空间压缩路线<br/>Pixel → 8x VAE → 32x DC-AE / 离散 VQ"]
    Root --> T2["2. 主干与注意力路线<br/>U-Net → DiT adaLN-Zero → adaLN-single<br/>→ Double+Single Hybrid → Linear Attn + Mix-FFN"]
    Root --> T3["3. 训练与采样加速路线<br/>DDPM → DDIM/DPM-Solver<br/>→ Flow Matching → Guidance Distillation"]
    Root --> T4["4. 条件控制与微调路线<br/>全量微调 → Zero-Conv / T2I-Adapter<br/>→ Decoupled Cross-Attn → Token-Concat + LoRA"]
    Root --> T5["5. 消费级显存工程路线<br/>BF16/FP16 → NF4/FP8/GGUF → Grad Checkpointing<br/>→ CPU Offload → Latent/Text 预缓存"]
```

---

## 二、五大优化轨道拆解

### 轨道 1：潜空间压缩优化路线（减少 Token 数量 $N$）
- **演进路径**：Pixel Space → SD-VAE **8× 压缩**（1024px → 128×128，Patch=2 得 4096 Token）→ **32× DC-AE**（1024px → 32×32，Token 数量骤降 16×）→ 离散化 **VQ-VAE/VQGAN**（用于统一 AR 模型）。
- **核心瓶颈与对策**：
  - 高倍率压缩容易出现高频纹理模糊与梯度衰减 → DC-AE 引入 **Residual Autoencoding**。
  - 离散 VQ 容易出现 **码本坍缩（Codebook Collapse）** → 使用 EMA 更新、死码本重置、FSQ/LFQ 或扩大码本容量并监控 Perplexity。
- **待验证问题**：32× DC-AE 在微小中文/英文文字渲染与人脸高频细节上相对 8× 16ch VAE 的折损边界在哪里？

### 轨道 2：主干与注意力效率优化路线（降低单步计算量与稳定深层训练）
- **演进路径**：
  - U-Net（纯卷积 + 局部感受野瓶颈）→ **DiT + `adaLN-Zero`**（全局建模 + 零初始化稳定收敛）。
  - **`adaLN-Zero` → `adaLN-single`**（PixArt：共享全局时间步调制矩阵，削减约 27% 参数量）。
  - **纯双流 MMDiT（SD3）→ 双流 + 单流混合（FLUX.1）**：前段双流做深度模态对齐，后段单流共享参数精炼，优化 12B 规模下的参数利用效率。
  - **标准注意力 $O(N^2)$ → ReLU Linear Attention $O(N)$ + Mix-FFN**（Sana）：利用结合律消去 $N\times N$ 注意力矩阵，再用 3×3 Depthwise Conv 弥补局部高频聚焦短板。
  - **位置与数值稳定性优化**：绝对 2D Sin-Cos → **Multi-axis 2D-RoPE**（任意宽高比外推）；加 **`QK-Norm`** 防止高分辨率训练注意力熵塌缩。

### 轨道 3：训练目标与采样加速路线（缩短推理步数 NFE）
- **演进路径**：
  - DDPM（噪声预测 $\epsilon$-pred，弯曲轨迹，50–1000 步）
  - → DDIM / DPM-Solver（高阶 ODE/SDE 求解，20–30 步）
  - → **Flow Matching / Rectified Flow**（直线插值路径 $x_t = (1-t)x_0 + t\epsilon$，速度场回归 + logit-normal 时间步采样 + 分辨率感知 Shift）
  - → **Guidance Distillation / Flow-DPM-Solver**（将 CFG 双倍前向蒸馏进单次前向，FLUX.1-schnell 可做到 1–4 步出图）。

### 轨道 4：条件控制与参数高效微调路线（不毁底座地注入新能力）
- **演进路径**：
  - 全量微调（易灾难性遗忘、显存爆炸）
  - → **ControlNet（Zero-Conv）**：锁底座 + 编码器副本 + 零卷积保护第 0 步分布。
  - → **T2I-Adapter**：极轻量多尺度特征注入，以轻微控制强度换取大幅降低的显存与延迟。
  - → **IP-Adapter（Decoupled Cross-Attn）**：独立参考图 K/V 投影，免微调实现风格/主体迁移。
  - → **DiT 时代统一控制（OminiControl / FLUX-ControlNet）+ LoRA / DoRA**：将控制条件直接转化为 Condition Token 拼接进 Joint Attention，配合低秩微调降低显存与存储开销。

### 轨道 5：8–16GB 消费级显存工程优化路线（跑得动 & 训得动）
- **叠加顺序建议**（按精度损失从低到高）：
  1. **混合精度**：优先 `BF16`（RTX 30/40 系原生稳定，防 FP16 溢出），否则 `FP16`。
  2. **离线预缓存（微调必做）**：提前用 VAE + 文本编码器（尤其 T5-XXL / Gemma-2-2B）把数据集 Latent 与 Prompt Embeddings 缓存到硬盘，训练时直接卸载编码器，可省下 4–10GB VRAM。
  3. **Gradient Checkpointing + PyTorch SDPA / FlashAttention**：用少量重算时间换取激活值显存大幅下降。
  4. **CPU / Sequential Offload**：推理时按模块/按层搬运权重，8GB 显存可推理 12B FLUX。
  5. **权重量化（NF4 / FP8 / GGUF Q4–Q8）+ 8-bit AdamW（优化器）**：大幅降低静态权重与优化器状态显存。

---

## 三、优化收益实测台账（随实验持续填写）

| 优化项 | 所属轨道 | Baseline 指标 | 优化后指标 | 实测收益 / 权衡代价 | 关联实验 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `adaLN-Zero` 零初始化 | 轨道 2 | _无零初始化 Loss/步数_ | _开启后 Loss/步数_ | _待填_ | `exp_01` |
| NF4 + CPU Offload (FLUX) | 轨道 5 | _OOM (>24GB)_ | _峰值 VRAM 待填_ | _显存 ↓ / 耗时 ↑ 待填_ | `exp_02` |
| 32× DC-AE vs 8× VAE | 轨道 1 | _1024px Latent / PSNR_ | _1024px Latent / PSNR_ | _Token ↓ 16× / 细节变化待填_ | `exp_03a` |
| ReLU Linear Attn vs SDPA | 轨道 2 | _Seq 4096 显存/延迟_ | _Seq 4096 显存/延迟_ | _待填_ | `exp_03b` |
| `Sana-0.6B` LoRA + GC | 轨道 4/5 | _全参估算显存_ | _LoRA 实测峰值显存_ | _待填_ | `exp_03c` |
| Zero-Init Control 分支 | 轨道 4 | _随机初始化第 0 步误差_ | _误差 `< 1e-6`_ | _保护预训练分布_ | `exp_04` |
| VQ-VAE EMA / 死码本重置 | 轨道 1 | _坍缩时 Perplexity_ | _修复后 Perplexity_ | _活跃码本比例提升待填_ | `exp_05a` |

---

## 四、场景选型决策树（学习完成后修订）

```mermaid
flowchart TD
    S["你的核心目标场景？"] --> C1["极致画质 + 复杂文字排版<br/>(显存 ≥12GB 可接受慢速/量化)"]
    S --> C2["8–12GB 极速出图 / 本地 LoRA 微调 / 4K 生成"]
    S --> C3["精准构图 / 姿态 / 风格一致性控制"]
    S --> C4["同时具备看图问答 + 文生图 (统一多模态)"]
    S --> C5["教学 / 魔改主干 / 验证新 Attention 或 Loss"]

    C1 --> R1["MMDiT: FLUX.1 (NF4/GGUF)<br/>或 SD3.5-Medium"]
    C2 --> R2["NVIDIA Sana-0.6B / 1.6B<br/>(DC-AE 32x + Linear Attn)"]
    C3 --> R3["ControlNet + IP-Adapter<br/>(或 DiT Token-Concat Control)"]
    C4 --> R4["Janus-Pro-1B (FP16 仅 ~3-4GB)<br/>进阶研究 Show-o / Transfusion"]
    C5 --> R5["facebookresearch/DiT<br/>或自研 MiniDiT + Flow Matching"]
```

---

## 五、优化灵感池（阅读源码时的随手记）

- _示例：如果在 `MiniDiT` 中同时引入 `2D-RoPE` 与 `ReLU Linear Attention`，RoPE 的相对位置编码能否在线性注意力核函数 $\phi(Q)\phi(K)^T$ 下保持有效？（提示：阶段 3 / Capstone 可验证！）_
- _待你在学习过程中持续补充……_
