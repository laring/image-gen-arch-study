# 阶段 4（W7–W8）：条件控制与适配器 — ControlNet / T2I-Adapter / IP-Adapter

- **核心定位**：工业界落地刚需——在不破坏基座模型预训练知识的前提下，精准注入空间构图、姿态与风格/主体一致性（原文档架构 4）。
- **算力需求**：8–16GB VRAM（自研 `MiniDiT` 分支 < 4GB；SD1.5/SDXL 或轻量 DiT 联合推理 6–12GB）。
- **关联实验**：`experiments/labs/s04_control_adapters/`、`exp_04`

---

## 一、阶段目标

1. 吃透 **ControlNet**（复制编码器 + **Zero Convolution**）与 **T2I-Adapter**（轻量多尺度特征金字塔）的设计权衡。
2. 掌握 **IP-Adapter** 的 **Decoupled Cross-Attention**，理解其如何在不修改原文本注意力的情况下注入参考图风格与主体。
3. 理解条件控制从 **U-Net 时代（多尺度特征相加）** 向 **DiT / MMDiT 时代（旁路 Block 注入 / Condition Token Concat）** 的范式演进。

---

## 二、必读论文与开源源码

### 论文
- *Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet)* — Zhang et al.
- *T2I-Adapter: Learning Adapters to Dig out More Controllable Ability for Text-to-Image Diffusion Models* — Mou et al.
- *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models* — Ye et al.
- 延伸选读：*OminiControl*（DiT 统一条件 Token 注入）

### 开源仓库与精读文件
- `huggingface/diffusers`
  - `ControlNetModel`（U-Net 时代）与 `FluxControlNetModel`（DiT 时代对照）
  - `T2IAdapter`
  - `IPAdapterAttnProcessor` / `IPAdapterAttnProcessor2_0`

---

## 三、核心数学与架构拆解

### 1. ControlNet 与 Zero Convolution
设冻结主干块为 $\mathcal{F}(\cdot; \Theta)$，可训练副本为 $\mathcal{F}(\cdot; \Theta_c)$，输入条件图 $c$，前后两个 $1\times 1$ 零卷积为 $\mathcal{Z}(\cdot; \Theta_{z1})$ 与 $\mathcal{Z}(\cdot; \Theta_{z2})$（权重与偏置初始均为 `0`）：

$$y_c = \mathcal{F}(x; \Theta) + \mathcal{Z}\Big(\mathcal{F}\big(x + \mathcal{Z}(c; \Theta_{z1}); \Theta_c\big); \Theta_{z2}\Big)$$

- **为什么第 0 步权重为 0 梯度却不为 0？** 对线性层 $y = W x + b$，反向传播时 $\frac{\partial L}{\partial W} = \frac{\partial L}{\partial y} x^T$，只要输入 $x \neq 0$ 且上游梯度 $\frac{\partial L}{\partial y} \neq 0$，第一步更新就能让 $W$ 离开零点开始学习！

### 2. IP-Adapter 的 Decoupled Cross-Attention
将文本特征 $c_t$ 与参考图 CLIP 视觉特征 $c_i$ 拆分为独立的 $K, V$ 投影（共享图像 Query $Q$）：

$$Z_{\text{new}} = \text{Attention}(Q, K_t, V_t) + \lambda \cdot \text{Attention}(Q, K_i, V_i)$$

其中 $K_t, V_t$ 参数冻结保持文本能力，$K_i, V_i$ 与图像特征投影层可训练；推理时通过调节 $\lambda$ 平滑控制参考图影响力。

### 3. 向 DiT 时代的演进
- U-Net 有清晰的 Encoder/Decoder 多尺度空间金字塔，适合特征相加。
- DiT 各层 Resolution 与维度恒定，因此现代控制逐渐演进为：**浅层 Block 复制旁路（FLUX-ControlNet）** 或 **直接将控制图编码为 Condition Token 与图像 Token 拼接进 Joint Attention（OminiControl / In-Context LoRA）**。

---

## 四、源码精读 Checklist

- [ ] 找到 `ControlNetModel` 中 `zero_module` 的实现以及残差是如何按多尺度回填进 U-Net 解码器的。
- [ ] 对比 `T2IAdapter` 与 `ControlNetModel` 的总参数量、额外 FLOPs 与输入预处理方式。
- [ ] 精读 `IPAdapterAttnProcessor2_0` 中 `encoder_hidden_states` 如何拆分成 `(txt_embeds, img_embeds)`，以及 `scale` 参数的作用位置。
- [ ] 阅读 `FluxControlNetModel` 源码，对比它与 U-Net 版 ControlNet 在结构上的最大差异。

---

## 五、8–16GB 实验任务书与验收标准

### 实验 `exp_04`：自研 Zero-Init + Decoupled Attn 单测与联合推理
1. 在阶段 1 的 `MiniDiT` 基础上编写：
   - **Zero-Init Control 分支**（输入灰度图或简单边缘特征，挂载到前几层 Block），编写单元测试断言 **初始化第 0 步时，加与不加控制分支的输出最大绝对误差 `< 1e-6`**，且反向传播一步后 Zero-Conv 权重梯度非零。
   - **Decoupled Cross-Attention 模块**，验证独立 `K_i/V_i` 梯度更新与 `scale=0` 时输出退化为纯文本分支。
2. 本地跑通一套 **Canny/Depth ControlNet + IP-Adapter** 联合推理管线，扫描 `controlnet_conditioning_scale`（如 `0.3 / 0.7 / 1.0`）× `ip_adapter_scale`（如 `0.2 / 0.6 / 1.0`）网格，保存 3×3 对比图并分析控制冲突与平衡规律。

### 验收标准
- [ ] `MiniDiT` 控制分支通过第 0 步误差 `< 1e-6` 与梯度非零单元测试。
- [ ] 产出 1 张 ControlNet × IP-Adapter 权重网格对比图及观察总结。

---

## 六、提炼至优化路线图的思考题

1. 对比 `ControlNet`、`T2I-Adapter` 与 `Token Concat` 三种范式，在**显存开销、控制精度、多条件叠加可扩展性**上如何排序？
2. 当空间 ControlNet 与语义 IP-Adapter 冲突（例如参考图姿势与骨架图不一致）时，工程上有哪些常见调参或掩码策略？

---

## 七、个人笔记与踩坑记录

- _[在此记录你的推导笔记、单测断言输出、联合控制冲突规律与报错经验]_
