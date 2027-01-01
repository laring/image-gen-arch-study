# 阶段 1（W1–W2）：DiT 基石与 Flow Matching 数学跃迁

- **核心定位**：整个学习路线的底层基石，代码最简、直觉最清晰。
- **算力需求**：< 4GB VRAM（MNIST / CIFAR-10 或预提取 Latent）。
- **关联实验**：`experiments/labs/s01_mini_dit/`、`exp_01`

---

## 一、阶段目标

1. 彻底理解视觉 Transformer 如何替代卷积 U-Net 完成扩散去噪（`Patchify` / `adaLN-Zero` / `unpatchify`）。
2. 完成从 **DDPM（噪声预测 $\epsilon$-pred）** 到 **Flow Matching / Rectified Flow（速度场回归 $v_\theta$）** 的数学思维跃迁。
3. 在本地独立手写并训练一个约 200–300 行 PyTorch 的 `MiniDiT + RectifiedFlow`。

---

## 二、必读论文与开源源码

### 论文
- *Scalable Diffusion Models with Transformers (DiT)* — Peebles & Xie
- *Flow Matching for Generative Modeling* — Lipman et al.
- *Flow Straight and Fast: Generating and Transferring Data with Rectified Flow* — Liu et al.

### 开源仓库与精读文件
- 仓库：`facebookresearch/DiT`
  - `models.py`：重点精读 `PatchEmbed`、`TimestepEmbedder`、`LabelEmbedder`、`DiTBlock`、`FinalLayer`、`DiT.unpatchify`、`DiT.initialize_weights`
  - `diffusion/gaussian_diffusion.py`：快速对照理解传统 DDPM 噪声调度与采样流程

---

## 三、核心数学与架构拆解

### 1. Rectified Flow 线性插值路径
设真实数据分布 $x_0 \sim p_{data}$，标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$，连续时间 $t \in [0, 1]$：

$$x_t = (1 - t) x_0 + t \epsilon$$

对时间 $t$ 求导得到目标速度场 $v^*(x_t, t) = \epsilon - x_0$，网络训练目标为均方误差回归：

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{x_0, \epsilon, t} \left[ \| v_\theta(x_t, t) - (\epsilon - x_0) \|_2^2 \right]$$

推理阶段从 $t=1$（纯噪声）积分至 $t=0$（清晰图像），常用 **Euler** 或 **Heun** 二阶 ODE 求解器。

### 2. `adaLN-Zero` 条件调制
相比 Cross-Attention 或拼接，`adaLN-Zero` 将时间步 $t$ 与条件 $c$ 之和经过 MLP 映射为 6 组向量：
$(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2)$。  
其中 $\gamma, \beta$ 对 LayerNorm 输出做仿射调制，门控参数 $\alpha_1, \alpha_2$ 经 **零初始化** 后，第 0 步残差块等价于恒等映射 $h_{out} = h_{in}$，显著稳定深层 Transformer 的早期梯度。

---

## 四、源码精读 Checklist

- [ ] 追踪输入 `(B, C, H, W)` 经 `PatchEmbed` 后变为 `(B, T, D)` 的维度变化与 `T = (H/p)*(W/p)`。
- [ ] 找到 `adaLN_modulation` 的最后一层 Linear 是如何被初始化为全 0 的。
- [ ] 阅读 `FinalLayer` 中如何同时把 Token 映射回 `p*p*out_channels` 并通过 `unpatchify` 还原图像。
- [ ] 对比 **uniform** 时间步采样与 SD3/FLUX 常用的 **logit-normal** 时间步采样对 loss 分配的影响。
- [ ] 对比 **CFG（Classifier-Free Guidance）** 在训练时随机丢弃条件与推理时 $v = v_{uncond} + s \cdot (v_{cond} - v_{uncond})$ 的实现。

---

## 五、8–16GB 实验任务书与验收标准

### 实验 `exp_01`：`MiniDiT` + `RectifiedFlow` 与 `adaLN-Zero` 消融
1. 在 `experiments/labs/s01_mini_dit/` 编写 `mini_dit.py` 与 `train_rf.py`。
2. 在 MNIST 或 CIFAR-10 上完成基线训练（约 15–30 分钟即可见清晰轮廓），用 Euler 步数 `10 / 20 / 50` 对比生成质量。
3. **消融实验**：对比「开启 `adaLN-Zero` 零初始化」vs「关闭零初始化（使用默认随机初始化）」的前 `N` 步 Loss 收敛曲线与梯度范数。
4. 记录峰值 VRAM、训练耗时与对比图到 `experiments/reports/exp_01_mini_dit.md` 与 `experiments/assets/`。

### 验收标准
- [ ] 不看源码即可画出 `DiTBlock` 的完整计算图与 Tensor Shape。
- [ ] 拥有可复现运行的 `MiniDiT` 训练与采样脚本（后续阶段 4 会直接在此基础上扩展 Control 分支！）。
- [ ] 至少产出 1 张生成样本图 + 1 张 `adaLN-Zero` 消融 Loss 曲线图。

---

## 六、提炼至优化路线图的思考题

1. 从 DDPM 切换到 Rectified Flow，为什么能用更少的采样步数（NFE）达到接近甚至更好的效果？
2. `adaLN-Zero` 给每个 Block 都配了一套独立的 6 维调制 MLP，随着模型变深会带来什么参数冗余？（**衔接阶段 3 的 `adaLN-single`！**）

---

## 七、个人笔记与踩坑记录

- _[在此记录你的推导笔记、张量维度疑惑、报错与解决经验]_
