"""
=====================================================================================================
run_experiments.py  --  RUN EVERY TRAINING RUN OF THE PROJECT, IN ORDER
=====================================================================================================
STAGES
    smoke : a tiny end-to-end check that the pipeline works (300 images per split, 1 epoch,
            head-only + LoRA r = 8, validation only). Takes ~1-2 minutes on a GPU.       -> runs/smoke/

    grid  : learning-rate search, on the VALIDATION split only (no test). For each method, try the
            3 learning rates in config.LR_GRID (LoRA at r = 8). If the best one is at the edge of
            its grid, try one more value beyond that edge. 9 runs (+ up to 3).       -> runs/grid/

    final : the real experiments, each with its method's best validation learning rate, each
            evaluated on the TEST split once:
              head-only, full fine-tuning, and LoRA at r = 1, 2, 4, 8, 16, 32, 64.   -> runs/final/
            Every LoRA rank reuses the learning rate found at r = 8, so rank is the only change.

    ablation : the placement ablation: LoRA on ALL linear layers at r = 8 (about the same number of
            trainable parameters as query + value at r = 32 from the final stage), with the same
            reused LoRA learning rate, evaluated on the TEST split once.             -> runs/ablation/

    all   : grid, then final, then ablation, then summarize.py (tables + plot). THE HEADLINE RESULT,
            one command. 20 training runs, ~3 hours on one RTX 3080.

RUN
    python run_experiments.py smoke
    python run_experiments.py grid
    python run_experiments.py final
    python run_experiments.py ablation
    python run_experiments.py all

Every training run is a separate `python train.py ...` process (so each starts with a clean GPU).
A run whose log file already exists is skipped, so an interrupted stage can simply be restarted.
=====================================================================================================
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import config
from train import run_name

SMOKE_DIR = Path(config.RUNS_DIR) / "smoke"
GRID_DIR = Path(config.RUNS_DIR) / "grid"
FINAL_DIR = Path(config.RUNS_DIR) / "final"
ABLATION_DIR = Path(config.RUNS_DIR) / "ablation"   # kept apart from final/, which summarize.py reads as the rank sweep


# =====================================================================================================
# 1. HELPERS  --  launch one training run; read results back from the logs
# =====================================================================================================
def run_training(method, lr, out_dir, rank=None, targets=config.DEFAULT_LORA_TARGETS, test=False,
                 extra_args=(), skip_existing=True):
    """Run `python train.py` once with these settings (unless its log already exists).

    `targets` (LoRA only): which layers get adapters, "qv" or "all" (see config.LORA_TARGET_SETS).
    """
    log_path = out_dir / f"{run_name(method, lr, rank, targets)}.json"
    if skip_existing and log_path.exists():
        print(f"skip (already done): {log_path}")
        return log_path

    command = [sys.executable, "train.py", "--method", method, "--lr", str(lr), "--out_dir", str(out_dir)]
    if rank is not None:
        command += ["--rank", str(rank)]
    if method == "lora":
        command += ["--targets", targets]
    if test:
        command += ["--test"]
    command += list(extra_args)

    print("\n>>> " + " ".join(command), flush=True)
    subprocess.run(command, check=True)   # check=True: stop everything if a run crashes
    return log_path


def read_log(path):
    return json.loads(Path(path).read_text())


def best_lr_on_validation(method):
    """Look at every grid run of `method` and return the learning rate with the highest val accuracy.

    Only VALIDATION accuracy is used here (grid runs never compute test accuracy).
    """
    rank = config.TUNING_RANK if method == "lora" else None
    candidates = config.LR_GRID[method] + list(config.LR_GRID_EXTENSION[method].values())

    val_acc_by_lr = {}
    for lr in candidates:
        path = GRID_DIR / f"{run_name(method, lr, rank)}.json"
        if path.exists():
            val_acc_by_lr[lr] = read_log(path)["best_val_acc"]

    if not val_acc_by_lr:
        sys.exit(f"No grid runs found for {method!r} in {GRID_DIR}. Run `python run_experiments.py grid` first.")
    return max(val_acc_by_lr, key=val_acc_by_lr.get), val_acc_by_lr


# =====================================================================================================
# 2. STAGE: SMOKE TEST
# =====================================================================================================
def stage_smoke():
    """Tiny end-to-end run: proves data loading, model building, training, validation and logging work."""
    tiny = ["--epochs", str(config.SMOKE_EPOCHS), "--subset", str(config.SMOKE_SUBSET),
            "--num_workers", "0"]   # 0 workers: skips the slow worker startup; fast enough for 300 images
    runs = [("head", None), ("lora", config.TUNING_RANK)]

    for method, rank in runs:
        middle_lr = config.LR_GRID[method][1]   # any sensible learning rate works for a smoke test
        run_training(method, middle_lr, SMOKE_DIR, rank=rank, extra_args=tiny, skip_existing=False)

    # Check that every run produced a log with a finite loss and an accuracy between 0 and 1.
    for method, rank in runs:
        log = read_log(SMOKE_DIR / f"{run_name(method, config.LR_GRID[method][1], rank)}.json")
        loss, acc = log["epochs"][-1]["train_loss"], log["best_val_acc"]
        assert math.isfinite(loss) and 0.0 <= acc <= 1.0, f"{log['run_name']}: bad loss/accuracy"
        print(f"{log['run_name']:20s} train loss {loss:.3f} | val acc {acc:.3f} | "
              f"{log['trainable_params']:,} trainable params")
    print("\nSMOKE TEST PASSED (logs in runs/smoke/)")


# =====================================================================================================
# 3. STAGE: LEARNING-RATE GRID (validation only)
# =====================================================================================================
def stage_grid():
    for method in ["head", "lora", "full"]:
        rank = config.TUNING_RANK if method == "lora" else None
        grid = config.LR_GRID[method]

        for lr in grid:
            run_training(method, lr, GRID_DIR, rank=rank)

        # Risk rule from the proposal: best LR on the edge of the grid -> try one more value past that edge.
        best_lr, _ = best_lr_on_validation(method)
        if best_lr == min(grid):
            print(f"{method}: best LR {best_lr:g} is the smallest in the grid -> trying one smaller value")
            run_training(method, config.LR_GRID_EXTENSION[method]["low"], GRID_DIR, rank=rank)
        elif best_lr == max(grid):
            print(f"{method}: best LR {best_lr:g} is the largest in the grid -> trying one larger value")
            run_training(method, config.LR_GRID_EXTENSION[method]["high"], GRID_DIR, rank=rank)

    print("\n=== Learning-rate grid: best validation accuracy per learning rate ===")
    for method in ["head", "lora", "full"]:
        best_lr, val_acc_by_lr = best_lr_on_validation(method)
        row = "  ".join(f"{lr:g}: {acc:.4f}" for lr, acc in sorted(val_acc_by_lr.items()))
        print(f"{method:5s} {row}   -> chosen {best_lr:g}")


# =====================================================================================================
# 4. STAGE: FINAL RUNS (each evaluated on test once)
# =====================================================================================================
def stage_final():
    chosen = {method: best_lr_on_validation(method)[0] for method in ["head", "lora", "full"]}
    print("learning rates chosen on validation:", {m: f"{lr:g}" for m, lr in chosen.items()})

    # The two baselines.
    run_training("head", chosen["head"], FINAL_DIR, test=True)
    run_training("full", chosen["full"], FINAL_DIR, test=True)

    # The main experiment: the rank sweep, all with the learning rate tuned at r = 8.
    for rank in config.RANKS:
        run_training("lora", chosen["lora"], FINAL_DIR, rank=rank, test=True)


# =====================================================================================================
# 5. STAGE: PLACEMENT ABLATION (evaluated on test once)
# =====================================================================================================
def stage_ablation():
    """LoRA on all linear layers at r = 8, compared with the final stage's query + value at r = 32.

    The two have about the same number of trainable parameters, so the comparison isolates WHERE
    the adapters go. The learning rate is the same one the rank sweep reuses (see config.py).
    """
    lora_lr = best_lr_on_validation("lora")[0]   # tuned on query + value at r = 8, validation only
    print(f"ablation: LoRA on {config.ABLATION_TARGETS!r} layers at r = {config.ABLATION_RANK}, "
          f"learning rate {lora_lr:g} (reused from the grid)")
    run_training("lora", lora_lr, ABLATION_DIR, rank=config.ABLATION_RANK,
                 targets=config.ABLATION_TARGETS, test=True)


# =====================================================================================================
# 6. STAGE: ALL (the headline result in one command)
# =====================================================================================================
def stage_all():
    import summarize   # imported here so the other stages do not need matplotlib
    stage_grid()
    stage_final()
    stage_ablation()
    summarize.main()


# =====================================================================================================
# 7. COMMAND LINE
# =====================================================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the project's experiments.")
    parser.add_argument("stage", choices=["smoke", "grid", "final", "ablation", "all"])
    stage = parser.parse_args().stage

    {"smoke": stage_smoke, "grid": stage_grid, "final": stage_final, "ablation": stage_ablation,
     "all": stage_all}[stage]()
