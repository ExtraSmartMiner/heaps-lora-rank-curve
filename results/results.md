# Results: test accuracy (single seed, seed = 0)

Learning rate chosen on validation per method; epoch = best validation epoch; test evaluated once per configuration.

| Method | Rank | LR | Trainable params | Best epoch | Val acc (%) | Test acc (%) | Peak GPU mem (GB) | s/step | Minutes | GPU | Git commit | Log file |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Head-only (linear probe) | - | 0.03 | 76,900 | 18 | 41.91 | 41.67 | 0.50 | 0.078 | 8.2 | NVIDIA GeForce RTX 3080 | `1a3bc06` | `runs/final/head_lr0.03.json` |
| LoRA (query + value) | 1 | 0.003 | 113,764 | 20 | 62.62 | 63.97 | 2.12 | 0.093 | 8.7 | NVIDIA GeForce RTX 3080 | `1a3bc06` | `runs/final/lora_r1_lr0.003.json` |
| LoRA (query + value) | 2 | 0.003 | 150,628 | 18 | 64.75 | 64.18 | 2.12 | 0.094 | 8.7 | NVIDIA GeForce RTX 3080 | `1a3bc06` | `runs/final/lora_r2_lr0.003.json` |
| LoRA (query + value) | 4 | 0.003 | 224,356 | 17 | 66.64 | 66.34 | 2.12 | 0.093 | 8.7 | NVIDIA GeForce RTX 3080 | `1a3bc06` | `runs/final/lora_r4_lr0.003.json` |
| LoRA (query + value) | 8 | 0.003 | 371,812 | 18 | 68.41 | 68.32 | 2.12 | 0.093 | 8.7 | NVIDIA GeForce RTX 3080 | `1a3bc06` | `runs/final/lora_r8_lr0.003.json` |
| LoRA (query + value) | 16 | 0.003 | 666,724 | 19 | 69.01 | 69.37 | 2.13 | 0.094 | 8.7 | NVIDIA GeForce RTX 3080 | `1a3bc06` | `runs/final/lora_r16_lr0.003.json` |
| LoRA (query + value) | 32 | 0.003 | 1,256,548 | 18 | 69.49 | 68.80 | 2.14 | 0.094 | 8.7 | NVIDIA GeForce RTX 3080 | `1a3bc06` | `runs/final/lora_r32_lr0.003.json` |
| LoRA (query + value) | 64 | 0.003 | 2,436,196 | 18 | 69.79 | 68.44 | 2.16 | 0.094 | 8.7 | NVIDIA GeForce RTX 3080 | `1a3bc06` | `runs/final/lora_r64_lr0.003.json` |
| Full fine-tuning | - | 0.0001 | 85,875,556 | 20 | 74.53 | 74.71 | 3.46 | 0.121 | 9.8 | NVIDIA GeForce RTX 3080 | `1a3bc06` | `runs/final/full_lr0.0001.json` |

**Flatten point:** r = 8 (smallest rank within 2 points of r = 64, which scores 68.44%).
**Hypothesis (flatten point <= 8):** supported (r = 8 is within 2 points of r = 64); r = 64 minus r = 8 = 0.12 points.
r = 64 minus each rank, in points: r=1: 4.47, r=2: 4.26, r=4: 2.10, r=8: 0.12, r=16: -0.93, r=32: -0.36, r=64: 0.00.
Single seed (0). Test-set sampling error of one accuracy number is about +/-0.8 points (sqrt(p(1-p)/n), n = 3,333), so gaps smaller than that are not clearly real.
