# 第 01 周学习日志（阶段 1 启动：YYYY-MM-DD ~ YYYY-MM-DD）

- **所属阶段**：阶段 1 — `DiT 基石与 Flow Matching 数学跃迁`
- **关联手册**：[01_dit_and_flow_matching.md](../stages/01_dit_and_flow_matching.md)
- **环境说明**：本机先完成日志初始化与理论/源码精读准备，**待切换新电脑后搭建 `experiments/labs/s01_mini_dit/` 脚手架并运行 `exp_01`**。
- **实际投入时长**：`0` 小时（理论 `0` h / 源码 `0` h / 实验 `0` h / 复盘 `0` h）
- **本周关键 Commit / 实验编号**：_待新电脑搭建 `exp_01` 后补充_

---

## 一、本周核心完成项

- [ ] **论文精读**：*Scalable Diffusion Models with Transformers (DiT)* — 重点关注整体架构、三种条件注入对比（In-Context / Cross-Attn / `adaLN-Zero`）与 Scaling 规律
- [ ] **源码精读**：`facebookresearch/DiT/models.py`
  - [ ] `PatchEmbed`：追踪 `(B, C, H, W)` → `(B, T, D)` 的维度变换
  - [ ] `TimestepEmbedder`：正弦时间步编码 + MLP 映射
  - [ ] `LabelEmbedder`：类别 Embedding 与 CFG 条件随机丢弃（`dropout_prob`）
  - [ ] `DiTBlock` & `adaLN-Zero`：6 组调制向量 $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2)$ 与门控残差
  - [ ] `FinalLayer` & `unpatchify`：Token 序列还原为 `(B, out_channels, H, W)`
  - [ ] `DiT.initialize_weights`：定位 `adaLN_modulation` 最后一层线性层零初始化的位置
- [ ] **前置预习**：Flow Matching / Rectified Flow 线性插值路径 $x_t = (1 - t)x_0 + t\epsilon$ 与速度场回归直觉
- [ ] **待新电脑完成后执行**：搭建 `experiments/labs/s01_mini_dit/`（`mini_dit.py` + `train_rf.py`）并跑通 `exp_01`

## 二、核心技术收获（用自己的话总结 3 点）

1. 
2. 
3. 

## 三、提炼出的优化洞察（同步至 `OPTIMIZATION_ROADMAP.md`）

- **发现的瓶颈**：
- **对应的架构/工程优化方案**：
- **实测收益与代价**：

## 四、踩坑记录与解决方案

| 问题现象 / 报错 | 根本原因 | 解决方案 |
| :--- | :--- | :--- |
|  |  |  |

## 五、遗留问题与下周计划

- **尚未彻底弄懂的问题**：
- **切换新电脑后的 3 个核心任务**：
  1. `git clone https://github.com/laring/image-gen-arch-study.git` 并按 [experiments/README.md](../experiments/README.md) 配置 Python / PyTorch 环境
  2. 在 `experiments/labs/s01_mini_dit/` 搭建 `MiniDiT` + `RectifiedFlow` 脚手架并跑通前向 Shape 单测
  3. 训练基线并完成 `adaLN-Zero` 开启 vs 关闭零初始化的 Loss 消融（`exp_01`）
