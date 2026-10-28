# Learning-rate grid (validation split only)

Each method's learning rate is chosen by best validation accuracy. LoRA is tuned at r = 8 and that learning rate is reused for every rank. The test split is never used here.

| Method | Learning rate | Best val acc (%) | Best epoch | Chosen | Log file |
|---|---|---|---|---|---|
| Head-only (linear probe) | 0.003 | 33.60 | 17 |  | `runs/grid/head_lr0.003.json` |
| Head-only (linear probe) | 0.01 | 38.88 | 17 |  | `runs/grid/head_lr0.01.json` |
| Head-only (linear probe) | 0.03 | 41.91 | 18 | **yes** | `runs/grid/head_lr0.03.json` |
| Head-only (linear probe) | 0.1 | 41.64 | 18 |  | `runs/grid/head_lr0.1.json` |
| LoRA (query + value) | 0.001 | 64.78 | 15 |  | `runs/grid/lora_r8_lr0.001.json` |
| LoRA (query + value) | 0.003 | 68.41 | 18 | **yes** | `runs/grid/lora_r8_lr0.003.json` |
| LoRA (query + value) | 0.01 | 19.02 | 1 |  | `runs/grid/lora_r8_lr0.01.json` |
| Full fine-tuning | 3e-05 | 65.59 | 20 |  | `runs/grid/full_lr3e-05.json` |
| Full fine-tuning | 0.0001 | 74.53 | 20 | **yes** | `runs/grid/full_lr0.0001.json` |
| Full fine-tuning | 0.0003 | 72.16 | 18 |  | `runs/grid/full_lr0.0003.json` |
