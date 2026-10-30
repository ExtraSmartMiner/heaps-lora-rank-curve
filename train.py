"""
=====================================================================================================
train.py  --  ONE TRAINING RUN: TRAIN, VALIDATE EVERY EPOCH, KEEP THE BEST EPOCH, (OPTIONALLY) TEST
=====================================================================================================
WHAT ONE RUN DOES
    1. Set every random seed (reproducibility).
    2. Build the train + val data loaders (data.py) and the model for the chosen method (model.py).
    3. For each of the 20 epochs:
         - train on the train split (AdamW, warmup + cosine learning-rate schedule, bf16 mixed precision)
         - measure loss and accuracy on the VALIDATION split
         - if this is the best validation accuracy so far, keep a copy of the trainable weights
    4. Put the best epoch's weights back into the model ("checkpoint selection on validation").
    5. Only if --test is given: evaluate those weights on the TEST split, once.
    6. Write a JSON log with everything needed to answer "which run produced this number?":
       config, seed, git commit, GPU, library versions, per-epoch results, test accuracy, timing, memory.

HOW THE TEST SPLIT IS PROTECTED
    The test loader is only created when --test is passed. The learning-rate grid runs never pass
    --test, so learning rates and epochs are always chosen on validation, never on test.

EXAMPLES
    python train.py --method lora --rank 8 --lr 3e-3                 # one LoRA run, validation only
    python train.py --method lora --rank 8 --lr 3e-3 --targets all   # LoRA on every linear layer
    python train.py --method full --lr 1e-4 --test --out_dir runs/final
    python train.py --method head --lr 1e-2 --epochs 1 --subset 300  # tiny quick check
=====================================================================================================
"""
import argparse
import json
import math
import platform
import random
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import peft
import torch
import torch.nn.functional as F
import torchvision
import transformers

import config
from data import make_loader
from model import build_model, count_parameters


# =====================================================================================================
# 1. COMMAND-LINE ARGUMENTS  --  what this run should do (defaults come from config.py)
# =====================================================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Train one model on FGVC-Aircraft.")
    parser.add_argument("--method", choices=["head", "lora", "full"], required=True,
                        help="head = linear probe, lora = LoRA adapters, full = full fine-tuning")
    parser.add_argument("--lr", type=float, required=True, help="peak learning rate")
    parser.add_argument("--rank", type=int, default=None, help="LoRA rank r (required for --method lora)")
    parser.add_argument("--targets", choices=list(config.LORA_TARGET_SETS), default=config.DEFAULT_LORA_TARGETS,
                        help="LoRA only: qv = query + value layers, all = every linear layer in the blocks")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--subset", type=int, default=None,
                        help="use only N random images per split (smoke test)")
    parser.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--data_dir", default=config.DATA_DIR)
    parser.add_argument("--out_dir", default=f"{config.RUNS_DIR}/manual", help="folder for the JSON log")
    parser.add_argument("--test", action="store_true",
                        help="after training, evaluate the best-validation-epoch weights on the TEST split")
    args = parser.parse_args()

    if args.method == "lora" and args.rank is None:
        parser.error("--method lora needs --rank")
    if args.method != "lora":
        args.rank = None      # rank and targets only mean something for LoRA
        args.targets = None
    return args


def run_name(method, lr, rank=None, targets=config.DEFAULT_LORA_TARGETS):
    """File name for a run's log, e.g. "lora_r8_lr0.003", "lora_all_r8_lr0.003" or "full_lr0.0001".

    The name is fully determined by the settings, so run_experiments.py can tell whether a run
    has already been done (and skip it) just by checking if the file exists.
    Query + value runs keep the name they had before --targets existed ("lora_r8_..."), so the
    rank sweep's existing logs are still found; other target sets get their name added.
    """
    if method != "lora":
        model_part = method
    elif targets == "qv":
        model_part = f"lora_r{rank}"
    else:
        model_part = f"lora_{targets}_r{rank}"
    return f"{model_part}_lr{lr:g}"


# =====================================================================================================
# 2. REPRODUCIBILITY  --  seed every random number generator we use
# =====================================================================================================
def set_seed(seed):
    """Same seed -> same classifier init, same LoRA A init, same shuffling, same augmentations."""
    random.seed(seed)          # Python's built-in random module
    np.random.seed(seed)       # NumPy
    torch.manual_seed(seed)    # PyTorch, on the CPU and on every GPU


# =====================================================================================================
# 3. LEARNING-RATE SCHEDULE  --  linear warmup, then cosine decay to 0
# =====================================================================================================
def warmup_cosine_schedule(optimizer, total_steps, warmup_steps):
    """Multiply the peak learning rate by a factor that depends on the step number:

        factor
        1.0 |      ___
            |    /     ``--.__
            |   /             ``-.
            |  /                  `-.
        0.0 |_/______________________`-_
            0   warmup               total_steps

    Warmup: the new classifier starts random, so its first gradients are large and noisy; small
    early steps keep them from wrecking the pretrained weights. Cosine decay: big steps early to
    make progress, tiny steps at the end to settle into a minimum.
    """
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps                              # 1/warmup ... 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)  # 0.0 ... 1.0
        return 0.5 * (1.0 + math.cos(math.pi * progress))                # 1.0 ... 0.0

    # LambdaLR sets: learning rate at step t = peak learning rate * factor(t)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# =====================================================================================================
# 4. ONE TRAINING EPOCH  --  a full pass over the training images
# =====================================================================================================
def train_one_epoch(model, loader, optimizer, scheduler, device):
    """Train for one epoch. Returns (mean training loss, training accuracy, seconds per step)."""
    model.train()
    loss_sum, correct, seen = 0.0, 0, 0
    start = time.perf_counter()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)   # (32, 3, 224, 224)
        labels = labels.to(device, non_blocking=True)   # (32,) integers 0-99

        # bf16 mixed precision: inside autocast, matrix multiplications run in bfloat16 (faster, less
        # memory) while the weights themselves stay float32. bf16 has the same exponent range as
        # float32, so gradients do not underflow and no loss scaling (GradScaler) is needed (fp16 would).
        # Only on the GPU: most CPUs have no fast bf16 math, so on a CPU (smoke test) we stay in float32.
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(pixel_values=images).logits  # (32, 100) raw class scores
            # Cross-entropy = -log(softmax probability of the correct class), averaged over the batch.
            # It penalizes the model for putting low probability on the true aircraft variant.
            loss = F.cross_entropy(logits, labels)

        loss.backward()                          # gradients for the trainable weights only
        optimizer.step()                         # AdamW update
        scheduler.step()                         # move to the next learning rate in the schedule
        optimizer.zero_grad(set_to_none=True)    # clear gradients for the next batch

        loss_sum += loss.item() * labels.numel()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.numel()

    seconds_per_step = (time.perf_counter() - start) / len(loader)
    # Note: training accuracy is measured on augmented (randomly cropped/flipped) images, with
    # the weights changing during the epoch, so it is only a rough indicator of fit.
    return loss_sum / seen, correct / seen, seconds_per_step


# =====================================================================================================
# 5. EVALUATION  --  loss and top-1 accuracy on the validation or test split
# =====================================================================================================
@torch.no_grad()   # no gradients needed for evaluation (saves memory and time)
def evaluate(model, loader, device):
    """Return (mean cross-entropy loss, top-1 accuracy). Top-1 = the highest-scoring class is correct."""
    model.eval()
    loss_sum, correct, seen = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(pixel_values=images).logits
        loss_sum += F.cross_entropy(logits.float(), labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.numel()

    return loss_sum / seen, correct / seen


# =====================================================================================================
# 6. BEST-EPOCH CHECKPOINT  --  keep a copy of the weights from the best validation epoch
# =====================================================================================================
def copy_trainable_weights(model):
    """Copy every trainable weight to CPU memory. Frozen weights never change, so we skip them."""
    return {name: p.detach().to("cpu", copy=True)
            for name, p in model.named_parameters() if p.requires_grad}


def restore_weights(model, saved):
    """Write a saved copy of the trainable weights back into the model."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in saved:
                p.copy_(saved[name])


# =====================================================================================================
# 7. PROVENANCE  --  record exactly which code and machine produced this run
# =====================================================================================================
def git_commit():
    """Return (commit hash, dirty?). dirty = tracked files had uncommitted changes when the run started."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        changes = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        return commit, changes != ""
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


def environment_info(device):
    commit, dirty = git_commit()
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "model": config.MODEL_NAME,
        "model_revision": config.MODEL_REVISION,
    }


# =====================================================================================================
# 8. MAIN  --  put it all together
# =====================================================================================================
def main():
    args = parse_args()
    name = run_name(args.method, args.lr, args.rank, args.targets)
    print(f"=== {name} | seed {args.seed} | {'TRAIN + VAL + TEST' if args.test else 'TRAIN + VAL'} ===")

    # ---- Setup: seeds, device, data, model -----------------------------------------------------------
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = make_loader("train", args.batch_size, args.num_workers, args.seed, args.subset, args.data_dir)
    val_loader = make_loader("val", args.batch_size, args.num_workers, args.seed, args.subset, args.data_dir)

    model = build_model(args.method, args.rank, args.targets).to(device)
    trainable, total = count_parameters(model)
    print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    # ---- Optimizer and schedule ------------------------------------------------------------------------
    # AdamW only receives the trainable weights, so frozen weights can never change.
    # AdamW = Adam (per-weight adaptive step sizes from running averages of the gradient and its square)
    # + "decoupled" weight decay (each step also shrinks every weight by lr * weight_decay).
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=config.WEIGHT_DECAY)

    total_steps = args.epochs * len(train_loader)                     # 20 * 105 = 2,100 for a full run
    warmup_steps = max(1, int(config.WARMUP_FRACTION * total_steps))  # 210
    scheduler = warmup_cosine_schedule(optimizer, total_steps, warmup_steps)

    # ---- Training loop -----------------------------------------------------------------------------------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    run_start = time.perf_counter()
    started = datetime.now().isoformat(timespec="seconds")

    epochs_log = []
    best_val_acc, best_epoch, best_weights = -1.0, None, None

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, sec_per_step = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        # Checkpoint selection on VALIDATION: remember the epoch with the highest val accuracy.
        # (Strictly greater, so on a tie the earlier epoch is kept.)
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            best_weights = copy_trainable_weights(model)

        epochs_log.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                           "val_loss": val_loss, "val_acc": val_acc,
                           "lr_end": scheduler.get_last_lr()[0], "sec_per_step": sec_per_step})
        print(f"epoch {epoch:2d}/{args.epochs} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.3f} acc {val_acc:.4f} | {sec_per_step:.3f} s/step"
              + ("  <- best" if best_epoch == epoch else ""))

    # ---- Restore the best epoch's weights ------------------------------------------------------------
    restore_weights(model, best_weights)
    # Sanity check: re-evaluating the restored weights on validation should reproduce the best
    # epoch's accuracy. This proves the test number below comes from the best-validation epoch.
    _, val_acc_after_restore = evaluate(model, val_loader, device)
    print(f"best epoch {best_epoch}: val acc {best_val_acc:.4f} "
          f"(re-evaluated after restoring weights: {val_acc_after_restore:.4f})")

    # ---- Test: only for final configurations ---------------------------------------------------------
    test_loss = test_acc = None
    if args.test:
        test_loader = make_loader("test", args.batch_size, args.num_workers, args.seed, args.subset, args.data_dir)
        test_loss, test_acc = evaluate(model, test_loader, device)
        print(f"TEST acc {test_acc:.4f}  (best-validation epoch {best_epoch})")

    # ---- Write the run log -----------------------------------------------------------------------------
    # Median seconds/step: epoch 1 includes the one-time worker startup, so the median is a fairer speed.
    log = {
        "run_name": name,
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "config": vars(args),
        # the exact layer names behind --targets, so the log still says which layers had LoRA if config.py changes
        "lora_target_modules": config.LORA_TARGET_SETS[args.targets] if args.method == "lora" else None,
        "environment": environment_info(device),
        "trainable_params": trainable,
        "total_params": total,
        "epochs": epochs_log,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "val_acc_after_restore": val_acc_after_restore,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "sec_per_step_median": statistics.median(e["sec_per_step"] for e in epochs_log),
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
        "total_minutes": (time.perf_counter() - run_start) / 60,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{name}.json"
    log_path.write_text(json.dumps(log, indent=2))
    print(f"log written: {log_path} ({log['total_minutes']:.1f} min)")


# Windows starts DataLoader worker processes by re-importing this file. This guard makes sure
# that only the main process runs main(); the workers just import the functions they need.
if __name__ == "__main__":
    main()
