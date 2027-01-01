# 实验报告：`exp_XX` — [实验标题]

- **日期**：YYYY-MM-DD
- **所属阶段**：阶段 X
- **关联脚本**：`experiments/labs/...`
- **关联架构 / 优化轨道**：`[例如：轨道 2 主干与注意力]`

---

## 一、实验目的与假设

- **想验证的核心问题**：
- **预期假设**：

## 二、软硬件环境与关键配置

| 项目 | 值 |
| :--- | :--- |
| GPU / VRAM | 例如：RTX 4070 Ti (12GB) |
| PyTorch / CUDA / Diffusers |  |
| 精度 / 量化策略 | `BF16` / `FP16` / `NF4` |
| 分辨率 / Batch Size / 步数 |  |
| 优化器与学习率（如训练） |  |
| 显存优化开关 | GC / Offload / Pre-cache / 8-bit AdamW |

## 三、定量结果与消融对比

| 组别 / 配置 | 峰值显存 (GB) | 耗时 / 吞吐 | 核心指标 (Loss / PSNR / Perplexity 等) | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| Baseline |  |  |  |  |
| Variant A |  |  |  |  |
| Variant B |  |  |  |  |

## 四、可视化结果

> 将轻量对比图（建议单张 < 1MB）存入 `experiments/assets/` 并用相对路径引用：

```markdown
![对比图描述](../assets/exp_XX_comparison.png)
```

## 五、核心发现与提炼的优化结论

- **哪些改动带来最大收益**：
- **副作用 / 适用边界**：
- **已同步更新的文档**：
  - [ ] [ARCHITECTURE_MATRIX.md](../../ARCHITECTURE_MATRIX.md)
  - [ ] [OPTIMIZATION_ROADMAP.md](../../OPTIMIZATION_ROADMAP.md)
  - [ ] [guide/COMPLETE_GUIDE.md](../../guide/COMPLETE_GUIDE.md)
