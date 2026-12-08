# Contributions

**Base repository:** [huggingface/peft](https://github.com/huggingface/peft) @ `v0.21.2`
(commit `eaa35c777c7ba554a2a3639ac9c79bb690f39a57`), used **unmodified** as an installed library.

**My contribution:** a new domain and a new evaluation. The LoRA paper's rank analysis was done on
language models (GPT-3). This project sweeps the LoRA rank from 1 to 64 on a Vision Transformer
(ViT-B/16) on a fine-grained image dataset (FGVC-Aircraft) and measures where the accuracy curve flattens,
against a head-only and a full fine-tuning baseline, each with its own learning rate tuned on validation.

| Component | Origin | What I changed |
|---|---|---|
| LoRA layers (`LoraConfig`, `get_peft_model`) | github.com/huggingface/peft @ commit `eaa35c7` (v0.21.2) | Unmodified; configured in `model.py` (query + value projections, α = 16, dropout 0, rank swept 1–64) |
| ViT-B/16 model code | github.com/huggingface/transformers @ commit `a906d3c` (v5.18.0) | Unmodified |
| Pretrained weights | huggingface.co/google/vit-base-patch16-224-in21k @ revision `b456956` | Unmodified; a new 768 → 100 classifier is added |
| `FGVCAircraft` dataset class | github.com/pytorch/vision @ commit `1f1a920` (v0.29.1) | Unmodified; I pass in my own image loader and transforms |
| Data pipeline (`data.py`, `download_data.py`) | Mine | Official splits, 20-px copyright-banner crop, augmentation, seeded loaders, split-size check |
| Model setup (`model.py`) | Mine; uses PEFT's `LoraConfig` / `get_peft_model` API | Head-only, LoRA and full fine-tuning variants; named LoRA target sets (query + value, or all linear layers); trainable-parameter counting |
| Training and evaluation (`train.py`) | Mine | Training loop, warmup + cosine schedule, bf16 autocast, best-validation-epoch selection, test evaluated once, seed control, `--targets` option, JSON run logs |
| Experiments (`config.py`, `run_experiments.py`) | Mine | Smoke test, per-method learning-rate grid on validation with the grid-edge rule, rank sweep r = 1 … 64, placement ablation (all linear layers at r = 8 vs. query + value at r = 32) |
| Analysis (`summarize.py`) | Mine | Results tables, ablation table with the error of a difference, accuracy-vs-trainable-parameters plot with standard-error bars, flatten point |
| Failure analysis (`plot_curves.py`, `results/failure_analysis.md`) | Mine | Per-epoch validation curves for the learning-rate grid, train-vs-validation gap per run, written failure analysis |

Full commit hashes: transformers `a906d3c4b65095f2308b6a6a193e934d03b8eb5d`,
torchvision `1f1a920d685d46dfbe187934b785b7ecb7a182f2`,
model revision `b4569560a39a0f1af58e3ddaf17facf20ab919b0`.

## Public implementations I did not use

- [microsoft/LoRA](https://github.com/microsoft/LoRA) (`loralib`, the LoRA authors' official code).
- PEFT's example notebook `examples/image_classification/image_classification_peft_lora.ipynb`, which applies LoRA
  to the same ViT checkpoint (query + value, a single rank r = 16) on Food-101.

The training and evaluation code in this repository was written for this project, not adapted from either.

## AI tool declaration

I used Claude Code (Claude Opus 5.5) to help write, comment and debug the code in this repository, run the
experiments, and draft the documentation (README, this file, `results/failure_analysis.md`), the presentation
slides and the final report. I made the final choices of question, design and baselines (in my proposal), and every reported number comes
from the code and the run logs in this repository.
