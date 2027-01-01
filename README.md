# Open-Source Image Generation Architecture Study (`image-gen-arch-study`)

> 面向 **8–16GB 消费级 GPU**、周期 **10–12 周（每周 8–12 小时）** 的开源图像生成模型架构系统学习仓库。  
> 从基础 **DiT** 与 **Flow Matching** 出发，贯通四大主流开源视觉生成范式，持续记录源码精读与本地实验，提炼可落地的**优化路线**，并最终汇总为一本可对外分享的**完整学习指南**。

---

## 仓库定位与信息流

- **覆盖对象**：4 大主流开源架构方向、9 个代表项目（`DiT`、`SD3/3.5`、`FLUX.1`、`PixArt-α/Σ`、`NVIDIA Sana`、`ControlNet` / `T2I-Adapter`、`IP-Adapter`、`Janus-Pro`、`Show-o` / `Transfusion`）
- **前置基础**：熟悉 PyTorch 与 Transformer，了解 DDPM 与 VAE 基本概念
- **算力约束**：单张 8–16GB VRAM 消费级显卡（配合 BF16/FP16、NF4/GGUF、Gradient Checkpointing、CPU Offload 与 Latent 预缓存）
- **核心产出**：学习笔记 + 可复现轻量实验 + 实测横向对比矩阵 + 优化路线图 + 完整学习指南

```mermaid
flowchart LR
    A["系统学习与实验记录<br/>stages/ + logs/ + experiments/"] --> B["架构对比与优化提炼<br/>ARCHITECTURE_MATRIX.md<br/>OPTIMIZATION_ROADMAP.md"]
    B --> C["汇总完整指南<br/>guide/COMPLETE_GUIDE.md"]
```

---

## 目录结构

```text
image-gen-arch-study/
├── README.md                                  # 仓库总览、进度仪表盘与协作/提交规范
├── STUDY_PLAN.md                              # W1–W12 按周详细学习计划与时间分配
├── ARCHITECTURE_MATRIX.md                     # 四大架构 9 大项目横向对比矩阵与本地基准台账
├── OPTIMIZATION_ROADMAP.md                    # 五维优化路线图、实测收益台账与选型决策树
├── stages/                                    # 六阶段学习手册（源码导读 + 公式 + 实验 + 笔记区）
│   ├── 01_dit_and_flow_matching.md            # 阶段 1：DiT 基石与 Flow Matching / Rectified Flow
│   ├── 02_mmdit_sd3_flux.md                   # 阶段 2：MMDiT — SD3/3.5 与 FLUX.1
│   ├── 03_efficient_dit_pixart_sana.md        # 阶段 3：高效 DiT — PixArt-α/Σ 与 NVIDIA Sana
│   ├── 04_conditional_control_adapters.md     # 阶段 4：条件控制 — ControlNet / T2I / IP-Adapter
│   ├── 05_unified_multimodal_janus_transfusion.md # 阶段 5：统一多模态 — Janus-Pro & Show-o/Transfusion
│   └── 06_capstone_and_review.md              # 阶段 6：全架构复盘与 Capstone 三选一
├── logs/                                      # 每周学习日志（week_01.md ~ week_12.md）
│   ├── README.md
│   └── TEMPLATE_weekly_log.md
├── experiments/                               # 轻量实验代码、报告与图表
│   ├── README.md                              # 8–16GB 低显存环境规范与显存速查表
│   └── TEMPLATE_experiment.md                 # 标准化实验记录模板
└── guide/                                     # 最终汇总结晶
    └── COMPLETE_GUIDE.md                      # 完整学习指南与优化路线（持续填补成稿）
```

### 快速导航

- 总计划：[STUDY_PLAN.md](./STUDY_PLAN.md)
- 横向对比：[ARCHITECTURE_MATRIX.md](./ARCHITECTURE_MATRIX.md)
- 优化路线：[OPTIMIZATION_ROADMAP.md](./OPTIMIZATION_ROADMAP.md)
- 完整指南草稿：[guide/COMPLETE_GUIDE.md](./guide/COMPLETE_GUIDE.md)
- 实验环境与低显存手册：[experiments/README.md](./experiments/README.md)
- 周报规范与模板：[logs/README.md](./logs/README.md) | [logs/TEMPLATE_weekly_log.md](./logs/TEMPLATE_weekly_log.md)

---

## 六阶段学习进度仪表盘

每完成一周或一个阶段，直接勾选以下复选框并提交：

| 状态 | 阶段 | 周期 | 核心主题与代表项目 | 手册链接 | 关键实验验收 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| - [ ] | 阶段 1 | W1–W2 | DiT 基石与 Flow Matching (`facebookresearch/DiT`) | [01_dit_and_flow_matching.md](./stages/01_dit_and_flow_matching.md) | 手写 `MiniDiT` + `RectifiedFlow` + `adaLN-Zero` 消融 |
| - [ ] | 阶段 2 | W3–W4 | MMDiT 极致画质 (`SD3/3.5`, `FLUX.1`) | [02_mmdit_sd3_flux.md](./stages/02_mmdit_sd3_flux.md) | Tensor Shape 单测 + 量化 FLUX Attention 可视化 |
| - [ ] | 阶段 3 | W5–W6 | 高效压缩 DiT (`PixArt-α/Σ`, `NVIDIA Sana`) | [03_efficient_dit_pixart_sana.md](./stages/03_efficient_dit_pixart_sana.md) | 8x vs 32x DC-AE + Linear Attn 基准 + `Sana-0.6B` LoRA |
| - [ ] | 阶段 4 | W7–W8 | 条件控制与适配器 (`ControlNet`, `T2I-Adapter`, `IP-Adapter`) | [04_conditional_control_adapters.md](./stages/04_conditional_control_adapters.md) | MiniDiT Zero-Init 分支单测 (`err < 1e-6`) + 联合控制推理 |
| - [ ] | 阶段 5 | W9–W10 | 统一多模态 (`Janus-Pro`, `Show-o`, `Transfusion`) | [05_unified_multimodal_janus_transfusion.md](./stages/05_unified_multimodal_janus_transfusion.md) | VQ-VAE 坍缩修复 + `Janus-Pro-1B` 双通路 + Omni-Mask 单测 |
| - [ ] | 阶段 6 | W11–W12 | 横向复盘、Capstone 三选一与完整指南成稿 | [06_capstone_and_review.md](./stages/06_capstone_and_review.md) | 补全 Matrix / Roadmap / Complete Guide |

### W1–W12 周度打卡

- [ ] **W1**：DiT 源码精读 + `MiniDiT` 搭建
- [ ] **W2**：Flow Matching 推导 + `RectifiedFlow` 训练与 `adaLN-Zero` 消融
- [ ] **W3**：SD3/3.5 双流 MMDiT、CLIP+T5 融合、`QK-Norm` 与 Shift 调度
- [ ] **W4**：FLUX.1 混合架构、2D-RoPE、单测与本地量化推理 Hook
- [ ] **W5**：PixArt `adaLN-single` 与 DC-AE 32x 压缩重建对比
- [ ] **W6**：Sana Linear Attention Benchmark + `Sana-0.6B` 轻量 LoRA 微调
- [ ] **W7**：ControlNet Zero-Conv / T2I-Adapter 与 MiniDiT 旁路实现
- [ ] **W8**：IP-Adapter Decoupled Cross-Attn + DiT 条件注入与联合推理
- [ ] **W9**：VQ-VAE 码本坍缩实验 + `Janus-Pro-1B` 本地部署与双通路追踪
- [ ] **W10**：Show-o / Transfusion 混合目标与 Omni-Attention Mask 实现
- [ ] **W11**：Capstone 课题实现与消融/微调实验
- [ ] **W12**：复盘总结、优化路线定稿与 `COMPLETE_GUIDE.md` 发布

---

## 日常学习与 Git 记录规范

1. **每周新建日志**：复制 `logs/TEMPLATE_weekly_log.md` 为 `logs/week_XX.md`，记录本周阅读、代码理解、实验数据、踩坑与下周计划。
2. **每次实验归档**：复制 `experiments/TEMPLATE_experiment.md` 为 `experiments/reports/exp_XX_topic.md`；轻量对比图放在 `experiments/assets/`（大权重与数据集已由 `.gitignore` 排除，切勿强制提交）。
3. **阶段复盘沉淀**：每完成一个阶段，顺手更新对应 `stages/*.md` 的笔记区，并把实测结论同步填入 [ARCHITECTURE_MATRIX.md](./ARCHITECTURE_MATRIX.md) 与 [OPTIMIZATION_ROADMAP.md](./OPTIMIZATION_ROADMAP.md)。
4. **推荐 Commit 信息规范**：
   - `notes(stage1): complete DiT adaLN-Zero source reading`
   - `exp(sana): benchmark linear attn vs sdpa peak VRAM`
   - `log(w03): add week 3 progress and SD3 notes`
   - `roadmap: record 32x DC-AE compression trade-off`
   - `guide: draft chapter 2 MMDiT architecture section`

---

## 致谢与参考源

本学习计划最初基于个人整理的开源绘图模型架构调研笔记设计，涵盖 Meta `DiT`、Stability AI `SD3/3.5`、Black Forest Labs `FLUX.1`、`PixArt-α/Σ`、NVIDIA `Sana`、`ControlNet`、`T2I-Adapter`、`IP-Adapter`、DeepSeek `Janus-Pro` 以及 `Show-o` / `Transfusion` 等开源项目与论文。
