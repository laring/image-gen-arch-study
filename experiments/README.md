# 实验区说明与 8–16GB 显存工程速查

本目录用于存放全部轻量实验代码、标准化实验报告与可提交的小型对比图表。

> **重要提醒**：`.gitignore` 已自动屏蔽 `*.safetensors`、`*.pt`、`*.pth`、`*.ckpt`、`*.gguf`、`data/`、`checkpoints/`、`hf_cache/`、`outputs/` 等大文件，**严禁将模型权重或原始数据集提交到 Git**。对比拼图等轻量 PNG/JPG（建议单张 < 1MB）可放入 `experiments/assets/` 随仓库版本管理。

---

## 推荐子目录结构

```text
experiments/
├── README.md                    # 本说明文件
├── TEMPLATE_experiment.md       # 实验报告模板
├── labs/                        # 按阶段存放可复现 Python / Notebook 脚本
│   ├── s01_mini_dit/
│   ├── s02_mmdit_probe/
│   ├── s03_sana_dcae_bench/
│   ├── s04_control_adapters/
│   ├── s05_vq_janus_omni/
│   └── s06_capstone/
├── reports/                     # 标准化实验报告（exp_01_*.md ~ exp_06_*.md）
└── assets/                      # 轻量结果图、Loss 曲线、Attention 热力图
```

---

## 8–16GB 消费级 GPU 推荐环境

```powershell
# 建议创建独立虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 核心依赖（PyTorch 请按本机 CUDA 版本从 pytorch.org 选择对应命令）
pip install diffusers transformers accelerate safetensors peft bitsandbytes pillow matplotlib einops
```

> 可选：如果本机编译环境允许，可按需安装 `flash-attn` 或 `xformers`；否则 PyTorch 2.x 内置的 `F.scaled_dot_product_attention`（SDPA）已自动启用高效 Flash/MemEfficient 后端。

---

## 8–16GB VRAM 显存优化速查表

| 技术手段 | 适用阶段 | 典型省显存效果 | 精度/速度影响 | Diffusers / PyTorch 用法要点 |
| :--- | :---: | :---: | :--- | :--- |
| `torch.bfloat16` | 推理/训练 | 相比 FP32 ↓ ~50% | 精度稳定（RTX 30/40 首选） | `torch_dtype=torch.bfloat16` |
| **Latent & Text 预缓存** | 微调必用 | ↓ 4–10 GB（免常驻 T5/VAE） | 无损且显著加速每个 Epoch | 提前离线编码并存盘为 `.pt` |
| **Gradient Checkpointing** | 训练/微调 | 激活值 ↓ 50–70% | 训练速度约 ↓ 15–25% | `model.enable_gradient_checkpointing()` |
| **Model / Sequential CPU Offload** | 推理 | ↓ 60–80%（可跑 12B） | 推理耗时增加 | `pipe.enable_sequential_cpu_offload()` |
| **NF4 / FP8 / GGUF 量化** | 推理/QLoRA | 权重 ↓ 50–75% | 轻微精度折损 | `bitsandbytes` `BitsAndBytesConfig(load_in_4bit=True)` |
| **8-bit AdamW** | 训练/微调 | 优化器状态 ↓ ~75% | 几乎无损 | `bitsandbytes.optim.AdamW8bit` |
| **LoRA / DoRA** | 微调 | 梯度与优化器大幅下降 | 适配下游任务高效灵活 | `peft.LoraConfig(...)` |

## 显存峰值统计参考代码片段

```python
import torch

torch.cuda.reset_peak_memory_stats()
# ... run forward / backward / inference ...
peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
print(f"Peak VRAM: {peak_gb:.2f} GB")
```
