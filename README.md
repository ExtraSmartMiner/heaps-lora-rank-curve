# Where does the LoRA rank curve flatten for a Vision Transformer?

Course project for CIS 4930 Generative AI (USF, Fall 2026), Wesley Heaps. Suggested Topic 6.

**Research question.** This project measures how the test accuracy of a LoRA-fine-tuned ViT-B/16 on
FGVC-Aircraft changes as the LoRA rank increases from 1 to 64, and at what rank the accuracy curve flattens.

**Hypothesis.** Following the LoRA paper (Hu et al., ICLR 2022), the *flatten point*, defined as the smallest rank whose
test accuracy is within 2 percentage points of r = 64, is at most r = 8. The hypothesis is wrong if r = 8 is more than
2 points below r = 64.

## Results

Single seed (0), one RTX 3080. Each method's learning rate was chosen on validation; the reported epoch is the best
validation epoch; test was evaluated once per configuration. Full table with logs: [`results/results.md`](results/results.md).
Learning-rate search: [`results/lr_grid.md`](results/lr_grid.md).

![Test accuracy vs trainable parameters](results/rank_curve.png)

| Method | Trainable params | LR | Val acc (%) | Test acc (%) |
|---|---|---|---|---|
| Head-only (linear probe) | 76,900 | 3e-2 | 41.91 | 41.67 |
| LoRA r = 1 | 113,764 | 3e-3 | 62.62 | 63.97 |
| LoRA r = 2 | 150,628 | 3e-3 | 64.75 | 64.18 |
| LoRA r = 4 | 224,356 | 3e-3 | 66.64 | 66.34 |
| LoRA r = 8 | 371,812 | 3e-3 | 68.41 | 68.32 |
| LoRA r = 16 | 666,724 | 3e-3 | 69.01 | 69.37 |
| LoRA r = 32 | 1,256,548 | 3e-3 | 69.49 | 68.80 |
| LoRA r = 64 | 2,436,196 | 3e-3 | 69.79 | 68.44 |
| Full fine-tuning | 85,875,556 | 1e-4 | 74.53 | 74.71 |

- **Flatten point: r = 8**, so the hypothesis is supported: r = 8 is 0.12 points below r = 64. Borderline case: r = 4 is
  2.10 points below r = 64, missing the 2-point threshold by only 0.10 points. The test-set sampling error of one
  accuracy number is about ±0.8 points, so the curve flattens somewhere around r = 4–8.
- Above r = 8 the test accuracy stays within about 1 point (68.3–69.4%), even though trainable parameters grow 6.5x.
- LoRA on query + value plateaus about 5–6 points below full fine-tuning (74.71%), so on this task extra rank on q/v
  does not close the gap. The planned placement ablation (LoRA on all linear layers) tests whether placement does.
- Failure case: LoRA at learning rate 1e-2 collapsed to chance accuracy as soon as warmup reached the peak LR
  (`runs/grid/lora_r8_lr0.01.json`), so the validation grid picked 3e-3.

These are single-seed numbers; differences of about 1 point are within noise.

## Quick start

Tested with Python 3.13 on Windows 11 with an NVIDIA RTX 3080 (10 GB).

```bash
python -m venv .venv                  # then activate it
pip install -r requirements.txt       # pinned versions (CUDA 13.0 builds of PyTorch)
python download_data.py               # FGVC-Aircraft, ~2.75 GB, from the official Oxford site -> data/
python run_experiments.py smoke       # SMOKE TEST: 300 images, 1 epoch, head-only + LoRA r=8
                                      #   (~1 min on an RTX 3080; ~5 min on a CPU only, i7-8700K, float32)
python run_experiments.py all         # HEADLINE RESULT: LR grid -> final runs -> tables + plot (~2.5 h on the GPU)
```

`run_experiments.py all` is the same as running `grid`, then `final`, then `python summarize.py`.
Runs whose log already exists in `runs/` are skipped, so an interrupted run can simply be restarted.

## How the experiment works

| Part | Setting |
|---|---|
| Model | `google/vit-base-patch16-224-in21k` (ViT-B/16, ImageNet-21k), pinned revision, new 768 → 100 classifier |
| Data | FGVC-Aircraft, 100 variants, official split: 3,334 train / 3,333 val / 3,333 test; 20-px copyright banner cropped off |
| Augmentation | train: RandomResizedCrop(224, scale 0.5–1.0) + horizontal flip; eval: Resize(256) + CenterCrop(224); same for every method |
| Methods | **head-only** (76,900 trainable params) · **LoRA** on query + value, α = 16, r ∈ {1, 2, 4, 8, 16, 32, 64} (76,900 + 36,864·r) · **full fine-tuning** (85,875,556) |
| Training | cross-entropy, AdamW (weight decay 0.01), batch 32, 20 epochs, 10% linear warmup + cosine decay, bf16 autocast, seed 0 |
| Learning rate | chosen per method on **validation** from a 3-value grid (head {3e-3, 1e-2, 3e-2}, LoRA {1e-3, 3e-3, 1e-2} at r = 8, full {3e-5, 1e-4, 3e-4}); LoRA's rate is reused for every rank |
| Checkpoint | the epoch with the best **validation** accuracy |
| Test | evaluated **once** per final configuration (`--test`); the grid runs never touch it |

All settings live in `config.py`.

## Files

| File | What it does |
|---|---|
| `config.py` | Every setting: model, data, training, LoRA, learning-rate grids, ranks |
| `download_data.py` | Downloads FGVC-Aircraft and checks the official split sizes |
| `data.py` | Image loading (banner crop), transforms, seeded DataLoaders |
| `model.py` | Builds the head-only / LoRA / full fine-tuning model; counts trainable parameters |
| `train.py` | One training run: train, validate every epoch, keep the best epoch, optionally test, write a JSON log |
| `run_experiments.py` | Runs the stages: `smoke`, `grid`, `final`, `all` |
| `summarize.py` | Reads the logs, writes `results/lr_grid.md`, `results/results.md`, `results/rank_curve.png` |
| `runs/grid/`, `runs/final/` | One JSON log per run |
| `CONTRIBUTIONS.md` | What comes from other code (pinned commits) and what is mine; AI tool declaration |

## Reproducibility

- **Seed:** set with `--seed` (default 0 in `config.py`), logged in every run. It fixes the classifier and LoRA
  initialization, the shuffling order and the augmentations.
- **Run logs:** every run writes `runs/<stage>/<method>[_r<rank>]_lr<lr>.json` with the full config, seed, git commit,
  GPU, library versions, per-epoch train/val loss and accuracy, best epoch, test accuracy (final runs only),
  seconds per step, peak GPU memory and wall time. Every number in `results/` points to the log it came from.
- **Single seed:** results come from one seed (the undergraduate bar) and are labeled as such. On the same GPU, re-running
  a configuration reproduced its validation accuracy and best epoch exactly (checked for head-only, LoRA r = 8 and full
  fine-tuning, which were each run in both the grid and the final stage). Other hardware may differ slightly.
- **Compute:** one RTX 3080. A 20-epoch LoRA run takes about 7–8 minutes, including per-epoch validation.
