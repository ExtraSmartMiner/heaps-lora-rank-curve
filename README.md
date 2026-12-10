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
Learning-rate search: [`results/lr_grid.md`](results/lr_grid.md). Error bars in the figure: +/-1 standard error from the
3,333 test images (about +/-0.8 points).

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
  does not close the gap. The placement ablation below shows that *where* the adapters go closes part of it.
- Failure case: LoRA at learning rate 1e-2 collapsed to chance accuracy as soon as warmup reached the peak LR
  (`runs/grid/lora_r8_lr0.01.json`), so the validation grid picked 3e-3.

These are single-seed numbers; differences of about 1 point are within noise.

### Placement ablation: which layers get LoRA, at about the same parameter count

Same learning rate (3e-3), seed, data, epochs and preprocessing; only the layers with adapters change.
Full table: [`results/ablation.md`](results/ablation.md).

| Placement | Rank | Trainable params | Val acc (%) | Test acc (%) |
|---|---|---|---|---|
| query + value | 32 | 1,256,548 | 69.49 | 68.80 |
| all linear layers (q, k, v, o, fc1, fc2) | 8 | 1,404,004 | 70.00 | 71.35 |

All linear layers at r = 8 is ahead on both splits: +2.55 points on test (2.3x the +/-1.1-point error of a difference)
but only +0.51 on validation (0.5x), so it is ahead, but the size of the lead is uncertain (single seed). The extra
12% parameters do not explain it: query + value at r = 64 has 1.7x more parameters and scores 68.44%.

### Failure analysis

[`results/failure_analysis.md`](results/failure_analysis.md): what did not work, why I think so, and what would resolve
it. It covers the learning-rate collapse, the noise above r = 8, how close r = 4 is to the flatten threshold, the gap to
full fine-tuning, and overfitting. Both figures are made from the per-epoch run logs (no extra training):

| [`results/lr_curves.png`](results/lr_curves.png) | [`results/train_val_gap.png`](results/train_val_gap.png) |
|---|---|
| ![Validation accuracy per epoch at three learning rates](results/lr_curves.png) | ![Train vs validation accuracy per epoch](results/train_val_gap.png) |

## How to run

Tested with Python 3.13 on Windows 11 with an NVIDIA RTX 3080 (10 GB). The smoke test is the quick check. The data
download is a one-time setup step, and retraining every run takes about 3 hours.

```bash
python -m venv .venv                  # then activate it
pip install -r requirements.txt       # pinned versions (CUDA 13.0 builds of PyTorch)
python download_data.py               # one time: FGVC-Aircraft, 2.75 GB, from the official Oxford site -> data/
                                      #   (about 2.5 min at ~19 MB/s, plus unpacking)
python run_experiments.py smoke       # SMOKE TEST: 300 images, 1 epoch, head-only + LoRA r=8
                                      #   (~1 min on an RTX 3080; ~5 min on a CPU only, i7-8700K, float32)
python run_experiments.py all         # HEADLINE RESULT: LR grid -> final runs -> ablation -> tables + plot
                                      #   (on a fresh clone this only rebuilds the tables from the committed logs;
                                      #   retraining all 20 runs takes ~3 h, see "Retraining from scratch" below)
```

The first training run also downloads the pretrained ViT-B/16 weights from Hugging Face (346 MB, once).

**No NVIDIA GPU or a Mac?** The `+cu130` builds in `requirements.txt` exist for Windows and Linux (they also run on
a CPU), but not for macOS. On a Mac, install the same versions from PyPI instead:
`pip install torch==2.14.1 torchvision==0.29.1 transformers==5.18.0 peft==0.21.2 numpy==2.5.2 pillow==12.3.0 matplotlib==3.11.2`.
Without a GPU the code runs in float32 on the CPU automatically; the smoke test is the part that is practical there.

`run_experiments.py all` is the same as running `grid`, then `final`, then `ablation`, then `python summarize.py`.
Runs whose log already exists in `runs/` are skipped, so an interrupted run can simply be restarted.

**Retraining from scratch on a fresh clone:** the 20 run logs behind the results are committed in `runs/`, so
`python run_experiments.py all` on a fresh clone skips every run and only rebuilds the tables. To redo the training,
move the committed logs aside first, then compare the new `results/` with the old logs:

```bash
mv runs runs_committed                # keep the original logs for comparison
python run_experiments.py all         # retrains all 20 runs (~3 h on an RTX 3080), writes runs/ and results/
```

Every table and figure can be regenerated from the committed run logs, with no training:

```bash
python summarize.py      # results/lr_grid.md, results.md, ablation.md, rank_curve.png
python plot_curves.py    # results/lr_curves.png, train_val_gap.png (failure analysis)
```

## How the experiment works

| Part | Setting |
|---|---|
| Model | `google/vit-base-patch16-224-in21k` (ViT-B/16, ImageNet-21k), pinned revision, new 768 → 100 classifier |
| Data | FGVC-Aircraft, 100 variants, official split: 3,334 train / 3,333 val / 3,333 test; 20-px copyright banner cropped off |
| Augmentation | train: RandomResizedCrop(224, scale 0.5–1.0) + horizontal flip; eval: Resize(256) + CenterCrop(224); same for every method |
| Methods | **head-only** (76,900 trainable params) · **LoRA** on query + value, α = 16, r ∈ {1, 2, 4, 8, 16, 32, 64} (76,900 + 36,864·r) · **full fine-tuning** (85,875,556) |
| Ablation | **LoRA on all linear layers** of the 12 blocks (q, k, v, o, fc1, fc2) at r = 8 (1,404,004), compared with query + value at r = 32 (1,256,548); `--targets all` |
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
| `run_experiments.py` | Runs the stages: `smoke`, `grid`, `final`, `ablation`, `all` |
| `summarize.py` | Reads the logs, writes `results/lr_grid.md`, `results/results.md`, `results/ablation.md`, `results/rank_curve.png` |
| `plot_curves.py` | Reads the per-epoch logs, writes the failure-analysis figures `results/lr_curves.png`, `results/train_val_gap.png` |
| `results/failure_analysis.md` | What did not work, why, and what would resolve it |
| `runs/grid/`, `runs/final/`, `runs/ablation/` | One JSON log per run |
| `CONTRIBUTIONS.md` | What comes from other code (pinned commits) and what is mine; AI tool declaration |

## Reproducibility

- **Seed:** set with `--seed` (default 0 in `config.py`), logged in every run. It fixes the classifier and LoRA
  initialization, the shuffling order and the augmentations.
- **Run logs:** every run writes `runs/<stage>/<method>[_r<rank>]_lr<lr>.json` (all-linear LoRA:
  `lora_all_r<rank>_lr<lr>.json`) with the full config, seed, git commit,
  GPU, library versions, per-epoch train/val loss and accuracy, best epoch, test accuracy (final runs only),
  seconds per step, peak GPU memory and wall time. Every number in `results/` points to the log it came from.
- **Single seed:** results come from one seed (the undergraduate bar) and are labeled as such. On the same GPU, re-running
  a configuration reproduced its validation accuracy and best epoch exactly (checked for head-only, LoRA r = 8 and full
  fine-tuning, which were each run in both the grid and the final stage). Other hardware may differ slightly.
- **Compute:** one RTX 3080. A 20-epoch LoRA run on query + value takes about 9 minutes, including per-epoch
  validation (all linear layers: about 11; full fine-tuning: about 10). All 20 runs logged in `runs/` took 2.9 hours.
