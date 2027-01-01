# 阶段 6（W11–W12）：全架构复盘、Capstone 实战与完整指南成稿

- **核心定位**：把前 10 周零散的源码理解、实验数据与踩坑经验收拢为**体系化的工程认知、可展示的 Capstone 作品与可对外发布的完整学习指南**。
- **算力需求**：8–16GB VRAM（三个课题均按单卡可落地规模设计）。
- **关联实验**：`experiments/labs/s06_capstone/`、`exp_06`

---

## 一、W11：Capstone 迷你综合课题（三选一）

选择最贴合你后续方向的一个课题，用 1 周时间完成「设计 → 实现 → 消融/评测 → 归档报告」闭环：

### 课题 A：架构魔改向 — 升级 `MiniDiT` 全能实验台
- **内容**：基于阶段 1 的 `MiniDiT + RectifiedFlow`，自由组合以下至少 2 项进阶特性并做严格消融对比：
  - `Multi-axis 2D-RoPE`（验证分辨率外推能力）
  - `adaLN-single`（对比参数量与收敛速度）
  - `ReLU Linear Attention + Mix-FFN`（对比显存峰值与生成质量）
  - `Zero-Init Control` 或 `Decoupled Cross-Attention`（验证可控引导效果）
- **核心产出**：模块清晰的可运行代码 + 消融指标表 + Loss/显存/样本对比图。

### 课题 B：高效微调向 — `Sana-0.6B` / 量化 `FLUX` 垂直风格 + 条件控制实战
- **内容**：构建 30–80 张风格或角色一致的精选数据集（含高质量 recaption 文本），完成 LoRA 微调，并与阶段 4 的控制管线（如骨架/边缘控制或参考图引导）结合，系统评测不同 rank / learning rate / 步数下的过拟合与泛化边界。
- **核心产出**：完整预缓存 + 微调 + 评测脚本 + 超参网格对比图集。

### 课题 C：多模态探针向 — `Janus-Pro-1B` 双通路内部表征深度拆解
- **内容**：基于阶段 5 本地部署的 `Janus-Pro-1B`，通过 Forward Hook 采集「理解通路（SigLIP）」与「生成通路（VQ）」在 LLM 前/中/后层的隐状态分布（如余弦相似度、激活范数、Attention 熵分布），撰写一篇源码级 + 表征级的深度分析报告。
- **核心产出**：探针脚本 + 跨层表征统计图 + 深度技术博客型报告。

---

## 二、W12：复盘定稿与完整指南发布 Checklist

### 1. 数据与结论闭环
- [ ] 补全 [ARCHITECTURE_MATRIX.md](../ARCHITECTURE_MATRIX.md) 中全部「待填」项与本地实测基准台账。
- [ ] 定稿 [OPTIMIZATION_ROADMAP.md](../OPTIMIZATION_ROADMAP.md)：核对五维优化收益实测台账、修正场景选型决策树、整理 Top 10 工程踩坑结论。
- [ ] 确认 `experiments/reports/` 下 `exp_01`–`exp_06` 均完整归档，图表链接无死链。

### 2. 完整学习指南成稿
- [ ] 按章节汇总 6 份 `stages/*.md` 精华，补全 [guide/COMPLETE_GUIDE.md](../guide/COMPLETE_GUIDE.md) 第 1–9 章。
- [ ] 移除 `COMPLETE_GUIDE.md` 中未完成的 `[待补]` 占位符，通读检查公式渲染与相对链接。

### 3. Git 发布与仓库整理
- [ ] 更新根 [README.md](../README.md) 进度仪表盘全部勾选。
- [ ] 确认仓库无大文件误提交（`git status` 与文件体积检查）。
- [ ] 提交定稿 Commit 并打版本标签：
  ```powershell
  git tag -a v1.0 -m "Complete 12-week open-source image generation study guide"
  git push origin main --tags
  ```

---

## 三、我的 Capstone 选型与记录

- **选定课题**：`[A / B / C]`
- **课题标题**：
- **核心假设与验收指标**：
- **最终结论摘要**：
