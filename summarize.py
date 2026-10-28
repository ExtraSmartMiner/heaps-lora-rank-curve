"""
=====================================================================================================
summarize.py  --  TURN THE RUN LOGS INTO RESULT TABLES AND THE MAIN PLOT
=====================================================================================================
WHAT IT READS
    runs/grid/*.json   learning-rate grid runs (validation accuracy only)
    runs/final/*.json  final runs (validation + test accuracy)

WHAT IT WRITES
    results/lr_grid.md      every grid run: which learning rate won for each method, on validation
    results/results.md      the main table (test accuracy, trainable parameters, memory, time, which
                            log file each number came from) + the flatten point + the hypothesis check
    results/rank_curve.png  the main figure: test accuracy vs. trainable parameters (log scale)

DEFINITIONS (from the proposal)
    flatten point = the smallest LoRA rank whose test accuracy is within 2 percentage points of r = 64
    hypothesis    = the flatten point is at most r = 8.
                    It is WRONG if r = 8 is more than 2 points below r = 64.

RUN
    python summarize.py
Every number it prints comes straight from the JSON logs; nothing is typed in by hand.
=====================================================================================================
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # draw to a file, no window needed
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import config

GRID_DIR = Path(config.RUNS_DIR) / "grid"
FINAL_DIR = Path(config.RUNS_DIR) / "final"
RESULTS_DIR = Path(config.RESULTS_DIR)

METHOD_LABEL = {"head": "Head-only (linear probe)", "lora": "LoRA (query + value)", "full": "Full fine-tuning"}
TEST_SET_SIZE = 3333   # official FGVC-Aircraft test split (checked by download_data.py)


# =====================================================================================================
# 1. READ THE LOGS
# =====================================================================================================
def load_logs(folder):
    """Read every JSON run log in `folder`. Each log also remembers its own file name (for provenance)."""
    logs = []
    for path in sorted(folder.glob("*.json")):
        log = json.loads(path.read_text())
        log["log_file"] = path.as_posix()
        logs.append(log)
    return logs


def pct(fraction):
    """0.6773 -> 67.73 (accuracy as a percentage)."""
    return 100.0 * fraction


# =====================================================================================================
# 2. LEARNING-RATE GRID TABLE (validation only)
# =====================================================================================================
def write_lr_grid_table(grid_logs):
    lines = ["# Learning-rate grid (validation split only)", "",
             "Each method's learning rate is chosen by best validation accuracy. LoRA is tuned at "
             f"r = {config.TUNING_RANK} and that learning rate is reused for every rank. "
             "The test split is never used here.", "",
             "| Method | Learning rate | Best val acc (%) | Best epoch | Chosen | Log file |",
             "|---|---|---|---|---|---|"]

    for method in ["head", "lora", "full"]:
        runs = sorted((g for g in grid_logs if g["config"]["method"] == method), key=lambda g: g["config"]["lr"])
        if not runs:
            continue
        winner = max(runs, key=lambda g: g["best_val_acc"])
        for g in runs:
            chosen = "**yes**" if g is winner else ""
            lines.append(f"| {METHOD_LABEL[method]} | {g['config']['lr']:g} | {pct(g['best_val_acc']):.2f} | "
                         f"{g['best_epoch']} | {chosen} | `{g['log_file']}` |")

    (RESULTS_DIR / "lr_grid.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# =====================================================================================================
# 3. MAIN RESULTS TABLE + FLATTEN POINT + HYPOTHESIS CHECK (test split)
# =====================================================================================================
def flatten_analysis(lora_runs):
    """Return (flatten rank, accuracy at r = 64, r = 8 gap) or None if r = 64 has not been run yet."""
    by_rank = {g["config"]["rank"]: g for g in lora_runs}
    if 64 not in by_rank:
        return None
    acc64 = pct(by_rank[64]["test_acc"])
    threshold = acc64 - config.FLATTEN_TOLERANCE_PTS
    # Smallest rank whose test accuracy is at least (r = 64 accuracy - 2 points).
    flatten_rank = min(r for r, g in by_rank.items() if pct(g["test_acc"]) >= threshold)
    gap8 = acc64 - pct(by_rank[8]["test_acc"]) if 8 in by_rank else None
    return flatten_rank, acc64, gap8


def write_results_table(final_logs):
    rows = sorted(final_logs, key=lambda g: g["trainable_params"])   # smallest model first
    lines = ["# Results: test accuracy (single seed, seed = 0)", "",
             "Learning rate chosen on validation per method; epoch = best validation epoch; "
             "test evaluated once per configuration.", "",
             "| Method | Rank | LR | Trainable params | Best epoch | Val acc (%) | Test acc (%) | "
             "Peak GPU mem (GB) | s/step | Minutes | GPU | Git commit | Log file |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in rows:
        c, env = g["config"], g["environment"]
        lines.append(
            f"| {METHOD_LABEL[c['method']]} | {c['rank'] or '-'} | {c['lr']:g} | {g['trainable_params']:,} | "
            f"{g['best_epoch']} | {pct(g['best_val_acc']):.2f} | {pct(g['test_acc']):.2f} | "
            f"{g['peak_gpu_mem_gb']:.2f} | {g['sec_per_step_median']:.3f} | {g['total_minutes']:.1f} | "
            f"{env['gpu']} | `{env['git_commit'][:7]}` | `{g['log_file']}` |")

    lora_runs = sorted((g for g in final_logs if g["config"]["method"] == "lora"), key=lambda g: g["config"]["rank"])
    analysis = flatten_analysis(lora_runs)
    if analysis:
        flatten_rank, acc64, gap8 = analysis
        lines += ["", f"**Flatten point:** r = {flatten_rank} (smallest rank within "
                      f"{config.FLATTEN_TOLERANCE_PTS:g} points of r = 64, which scores {acc64:.2f}%)."]
        if gap8 is not None:
            verdict = ("supported (r = 8 is within 2 points of r = 64)" if gap8 <= config.FLATTEN_TOLERANCE_PTS
                       else "rejected (r = 8 is more than 2 points below r = 64)")
            lines.append(f"**Hypothesis (flatten point <= 8):** {verdict}; r = 64 minus r = 8 = {gap8:.2f} points.")

        # How far each rank is below r = 64 (negative = above r = 64), so borderline cases are visible.
        gaps = ", ".join(f"r={g['config']['rank']}: {acc64 - pct(g['test_acc']):.2f}" for g in lora_runs)
        lines.append(f"r = 64 minus each rank, in points: {gaps}.")

        # Uncertainty of a single accuracy number from having a finite test set: the standard error of a
        # proportion, sqrt(p * (1 - p) / n), with p = accuracy and n = number of test images.
        p, n = acc64 / 100, TEST_SET_SIZE
        std_err = 100 * math.sqrt(p * (1 - p) / n)
        lines.append(f"Single seed (0). Test-set sampling error of one accuracy number is about +/-{std_err:.1f} "
                     f"points (sqrt(p(1-p)/n), n = {n:,}), so gaps smaller than that are not clearly real.")

    (RESULTS_DIR / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return analysis


# =====================================================================================================
# 4. THE MAIN FIGURE: TEST ACCURACY vs. TRAINABLE PARAMETERS
# =====================================================================================================
# Colors (validated, colorblind-safe categorical palette; the first three slots) and chart ink.
SURFACE, TEXT, TEXT_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRIDLINE, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def human_count(x, _pos=None):
    """Axis label for a parameter count: 100000 -> '100K', 2000000 -> '2M'."""
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:g}K"
    return f"{x:g}"


def plot_rank_curve(final_logs, analysis):
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # ---- LoRA: one line through the ranks, each point labeled with its rank ---------------------------
    lora = sorted((g for g in final_logs if g["config"]["method"] == "lora"), key=lambda g: g["config"]["rank"])
    if lora:
        xs = [g["trainable_params"] for g in lora]
        ys = [pct(g["test_acc"]) for g in lora]
        ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{METHOD_LABEL['lora']}, r = 1 ... 64", zorder=3)
        for g, x, y in zip(lora, xs, ys):
            # Label above-left of each point: the curve rises to the right, so this stays clear of the line.
            ax.annotate(f"r={g['config']['rank']}", (x, y), textcoords="offset points", xytext=(-5, 6),
                        ha="right", fontsize=8, color=TEXT_2)

    # ---- The two baselines: one point each, different marker shapes (not color alone) -----------------
    # (method, color, marker, label offset): head-only sits at the far left -> label to its right;
    # full fine-tuning sits at the far right -> label to its left.
    for method, color, marker, dx in [("head", ORANGE, "s", 9), ("full", AQUA, "D", -9)]:
        for g in final_logs:
            if g["config"]["method"] == method:
                x, y = g["trainable_params"], pct(g["test_acc"])
                ax.scatter(x, y, color=color, marker=marker, s=60,
                           edgecolors=SURFACE, linewidths=1.5, label=METHOD_LABEL[method], zorder=4)
                ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(dx, 0),
                            ha="left" if dx > 0 else "right", va="center", fontsize=8, color=TEXT_2)

    # ---- Flatten threshold: 2 points below r = 64 ------------------------------------------------------
    if analysis:
        flatten_rank, acc64, _ = analysis
        threshold = acc64 - config.FLATTEN_TOLERANCE_PTS
        ax.axhline(threshold, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.annotate(f"r = 64 minus {config.FLATTEN_TOLERANCE_PTS:g} pts (flatten point: r = {flatten_rank})",
                    (0.99, threshold), xycoords=("axes fraction", "data"), textcoords="offset points",
                    xytext=(0, -4), ha="right", va="top", fontsize=8, color=MUTED)

    # ---- Axes, labels, styling -------------------------------------------------------------------------
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(human_count))
    ax.margins(x=0.06, y=0.12)   # breathing room so no point or label touches the frame
    ax.set_xlabel("Trainable parameters (log scale)", color=TEXT_2)
    ax.set_ylabel("Test accuracy (%)", color=TEXT_2)
    ax.set_title("Test accuracy vs. trainable parameters: ViT-B/16 on FGVC-Aircraft (100 classes)",
                 color=TEXT, fontsize=11, loc="left", pad=22)
    ax.text(0, 1.02, "Single seed (0). Learning rate tuned on validation per method; "
                     "LoRA reuses the rate tuned at r = 8.",
            transform=ax.transAxes, fontsize=8.5, color=TEXT_2)
    ax.grid(True, which="major", color=GRIDLINE, linewidth=0.6, zorder=0)
    ax.tick_params(colors=MUTED, labelcolor=TEXT_2, labelsize=8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT)

    fig.tight_layout()
    out = RESULTS_DIR / "rank_curve.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"figure written: {out}")


# =====================================================================================================
# 5. MAIN
# =====================================================================================================
def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    grid_logs = load_logs(GRID_DIR)
    if grid_logs:
        write_lr_grid_table(grid_logs)
    else:
        print(f"no grid runs in {GRID_DIR} yet")

    final_logs = load_logs(FINAL_DIR)
    if final_logs:
        print()
        analysis = write_results_table(final_logs)
        plot_rank_curve(final_logs, analysis)
    else:
        print(f"no final runs in {FINAL_DIR} yet")


if __name__ == "__main__":
    main()
