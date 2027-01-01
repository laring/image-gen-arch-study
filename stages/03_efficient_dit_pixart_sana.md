# 阶段 3（W5–W6）：高效压缩与单流 DiT — PixArt-α/Σ 与 NVIDIA Sana

- **核心定位**：与阶段 2 形成鲜明对照，代表开源界**极致算力效率与消费级显卡友好**的巅峰方向（原文档架构 3）。
- **算力需求**：8–16GB VRAM 非常充裕；**`Sana-0.6B` 可直接在单张 12GB 显卡上跑通 LoRA 微调**。
- **关联实验**：`experiments/labs/s03_sana_dcae_bench/`、`exp_03a` / `exp_03b` / `exp_03c`

---

## 一、阶段目标

1. 理解 **PixArt-α/Σ** 如何通过 `adaLN-single`、弱监督重标注与渐进高分辨率训练大幅削减预训练算力门槛。
2. 深入掌握 **NVIDIA Sana** 的三大支柱：**DC-AE（32× 深度压缩）**、**ReLU Linear Attention（$O(N)$）+ Mix-FFN**、**Gemma-2-2B 轻量化文本编码器**。
3. 在本地拿到 **8× VAE vs 32× DC-AE** 和 **SDPA vs Linear Attention** 的真实基准数字，并完成 `Sana-0.6B` 轻量 LoRA 微调。

---

## 二、必读论文与开源源码

### 论文
- *PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis*
- *PixArt-Σ: Weak-to-Strong Training of Diffusion Transformer for 4K Text-to-Image Generation*
- *Deep Compression Autoencoder for Efficient High-Resolution Diffusion Models (DC-AE)*
- *SANA: Efficient High-Resolution Image Synthesis with Linear Diffusion Transformers*

### 开源仓库与精读文件
- `PixArt-alpha/PixArt-sigma`：关注 `adaLN-single` 实现与 Cross-Attention DiT 块
- `NVlabs/Sana`（及 `diffusers` 中的 `SanaTransformer2DModel` 与 `AutoencoderDC`）：
  - `LinearAttention` / `LiteLA`（ReLU 核函数线性注意力）
  - `GLUMBConv` / `Mix-FFN`（$3\times 3$ 深度可分离卷积补足局部感知）
  - `Flow-DPM-Solver` 采样调度

---

## 三、核心数学与架构拆解

### 1. `adaLN-single` 参数瘦身（PixArt）
传统 `adaLN-Zero` 在每一层都独立维护一份时间步 MLP；`adaLN-single` 仅在第 0 层用一套全局共享 MLP 生成时间步调制向量，后续每层只需叠加一个极小的可学习偏置表（`scale_shift_table`），参数量直接削减约 27%。

### 2. 高倍率潜空间压缩：DC-AE (32×) vs SD-VAE (8×)
以 `1024×1024` 图像为例：
- **8× VAE**（Patch=2）：Latent 为 `128×128`，Transformer Token 数 $N = 64 \times 64 = 4096$。
- **32× DC-AE**（Patch=1）：Latent 直接为 `32×32`，Transformer Token 数 $N = 32 \times 32 = 1024$（若与 Patch=1 的高压缩配合，相较 8× 直接压缩 16× 的注意力序列面积，1024px 仅需 1024 Token，4K 也仅为 16384 级可线性计算）。
- **Residual Autoencoding**：在编解码器上下采样处加入非参数空间到通道（PixelShuffle / Unshuffle）的残差旁路，解决高压缩率下的梯度流与高频纹理崩溃。

### 3. ReLU Linear Attention + Mix-FFN（Sana）
利用矩阵乘法结合律消去显式 $N \times N$ 注意力权重矩阵，将复杂度从 $O(N^2 d)$ 降至 $O(N d^2)$：

$$\text{Attn}(Q, K, V) = \frac{\phi(Q) \left(\phi(K)^T V\right)}{\phi(Q) \left(\phi(K)^T \mathbf{1}\right)}, \quad \phi(x) = \text{ReLU}(x)$$

因为线性注意力在尖锐局部聚焦（sharp local attention）上弱于 Softmax，Sana 用 **Mix-FFN（GLUMBConv）** 在 FFN 中嵌入 $3\times 3$ 深度可分离卷积作为局部细节补偿。

---

## 四、源码精读 Checklist

- [ ] 找到 `adaLN-single` 的全局 `t_block` 与每层 `scale_shift_table` 源码实现。
- [ ] 阅读 `AutoencoderDC` 中 Residual Shortcut 在下采样/上采样阶段如何做通道重组。
- [ ] 精读 `LiteLA` / ReLU Linear Attention 的 **FP32 归约防溢出** 细节（$\phi(K)^T V$ 累加时为何常切 FP32？）。
- [ ] 阅读 `GLUMBConv`（Mix-FFN）中 `1×1 conv → 3×3 dwconv → gated act → 1×1 conv` 的数据流。
- [ ] 对比 Sana 使用的 `Gemma-2-2B`（Decoder-only LLM）与 SD3/FLUX 使用的 `T5-XXL`（Encoder）在文本提示词模板与显存上的差异。

---

## 五、8–16GB 实验任务书与验收标准

### 实验 `exp_03a`：8× VAE vs 32× DC-AE 重建质量对比
- 选取 5–10 张包含**人脸高频纹理、建筑线条、密集小文字**的 `1024×1024` 图片，分别经过 SD-VAE (8×) 与 DC-AE (32×) 编解码，计算 PSNR/SSIM，保存放大局部对比图与 Latent 显存对比。

### 实验 `exp_03b`：SDPA vs ReLU Linear Attention 基准测试
- 固定 `head_dim` 与 `Batch Size`，在 Sequence Length = `256, 512, 1024, 2048, 4096` 下实测标准 PyTorch SDPA 与 ReLU Linear Attention 的前+反向峰值显存与单步延迟，绘制对比曲线。

### 实验 `exp_03c`：`Sana-0.6B` 本地轻量 LoRA 微调
- 准备 20–50 张单一风格或角色的小数据集，**先离线预缓存 Latent 与文本 Embedding**，再开启 `BF16` + `Gradient Checkpointing` + `LoRA` 完成本地微调，保存微调前后对比图。

### 验收标准
- [ ] 三份实测数据全部写入 [ARCHITECTURE_MATRIX.md](../ARCHITECTURE_MATRIX.md) 与 [OPTIMIZATION_ROADMAP.md](../OPTIMIZATION_ROADMAP.md)。
- [ ] 至少产出 1 张 8× vs 32× 局部细节对比图 + 1 张 Linear Attn vs SDPA 显存/延迟曲线图 + 1 组 `Sana-0.6B` LoRA 前后对比图。

---

## 六、提炼至优化路线图的思考题

1. 在你的实测中，32× DC-AE 哪一类图像高频信息损失最明显？在什么业务场景下它远比 8× 划算？
2. 当 Sequence Length 很短（如 256 或 512）时，ReLU Linear Attention 一定比 FlashAttention 快吗？交叉点（Crossover Point）大约出现在多长的序列？

---

## 七、个人笔记与踩坑记录

- _[在此记录你的推导笔记、实测交叉点数字、LoRA 超参心得与报错经验]_
