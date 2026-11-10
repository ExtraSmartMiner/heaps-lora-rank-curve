"""
=====================================================================================================
summarize.py  --  TURN THE RUN LOGS INTO RESULT TABLES AND THE MAIN PLOT
=====================================================================================================
WHAT IT READS
    runs/grid/*.json   learning-rate grid runs (validation accuracy only)
    runs/final/*.json  final runs (validation + test accuracy)
    runs/ablation/*.json  the placement ablation run (validation + test accuracy)

WHAT IT WRITES
    results/lr_grid.md      every grid run: which learning rate won for each method, on validation
    results/results.md      the main table (test accuracy, trainable parameters, memory, time, which
                            log file each number came from) + the flatten point + the hypothesis check
    results/ablation.md     the placement ablation: all linear layers at r = 8 vs. query + value at
                            r = 32 (about the same parameter count), the gap, and how noisy that gap is
    results/rank_curve.png  the main figure: test accuracy vs. trainable parameters (log scale),
                            with the ablation run as its own marker, the two baselines as horizontal
                            lines, and +/-1 standard-error bars (large fonts, so it also works on a slide)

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
ABLATION_DIR = Path(config.RUNS_DIR) / "ablation"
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


def std_err_pts(acc_pct, n=TEST_SET_SIZE):
    """Uncertainty of ONE accuracy number from having a finite evaluation set, in points.

    Standard error of a proportion, sqrt(p * (1 - p) / n), with p = accuracy and n = number of images.
    It only covers which images happen to be in the split, not seed-to-seed variation.
    """
    p = acc_pct / 100
    return 100 * math.sqrt(p * (1 - p) / n)


def lora_targets(log):
    """Which layers got LoRA adapters: "qv" or "all" (see config.LORA_TARGET_SETS).

    Logs written before the --targets option existed (commit dd7b0ac) have no "targets" entry.
    All of those runs used query + value, which was the only placement the code had then.
    """
    return log["config"].get("targets", "qv")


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

        # Uncertainty of a single accuracy number from having a finite test set (see std_err_pts).
        lines.append(f"Single seed (0). Test-set sampling error of one accuracy number is about "
                     f"+/-{std_err_pts(acc64):.1f} points (sqrt(p(1-p)/n), n = {TEST_SET_SIZE:,}), "
                     f"so gaps smaller than that are not clearly real.")

    (RESULTS_DIR / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return analysis


# =====================================================================================================
# 4. PLACEMENT ABLATION TABLE (test split): all linear layers at r = 8 vs. query + value at r = 32
# =====================================================================================================
TARGETS_LABEL = {"qv": "query + value", "all": "all linear layers"}


def find_lora_run(logs, targets, rank):
    """The LoRA run with these target layers and this rank, or None if it has not been run."""
    for g in logs:
        if g["config"]["method"] == "lora" and lora_targets(g) == targets and g["config"]["rank"] == rank:
            return g
    return None


def write_ablation_table(ablation_logs, final_logs):
    """Compare the two placements at about the same number of trainable parameters.

    Both runs use the same learning rate (3e-3, tuned on query + value at r = 8), the same seed,
    data, epochs and preprocessing, so the placement of the adapters is the only thing that changes.
    """
    qv = find_lora_run(final_logs, "qv", config.ABLATION_MATCHED_QV_RANK)
    al = find_lora_run(ablation_logs, config.ABLATION_TARGETS, config.ABLATION_RANK)
    if qv is None or al is None:
        print("ablation table skipped: need both the query + value run (runs/final/) and the ablation run "
              "(runs/ablation/)")
        return

    lines = ["# Placement ablation: where the LoRA adapters go, at about the same parameter count", "",
             "Same learning rate (tuned on query + value at r = 8, validation only), seed, data, epochs and "
             "preprocessing; only the layers that get adapters change. Test evaluated once per run.", "",
             "| Placement | Layers with LoRA | Rank | LR | Trainable params | Best epoch | Val acc (%) | "
             "Test acc (%) | Peak GPU mem (GB) | s/step | Git commit | Log file |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in [qv, al]:
        c, targets = g["config"], lora_targets(g)
        layers = ", ".join(config.LORA_TARGET_SETS[targets])
        lines.append(
            f"| {TARGETS_LABEL[targets]} | {layers} | {c['rank']} | {c['lr']:g} | {g['trainable_params']:,} | "
            f"{g['best_epoch']} | {pct(g['best_val_acc']):.2f} | {pct(g['test_acc']):.2f} | "
            f"{g['peak_gpu_mem_gb']:.2f} | {g['sec_per_step_median']:.3f} | "
            f"`{g['environment']['git_commit'][:7]}` | `{g['log_file']}` |")

    # ---- The gap, on both splits ----------------------------------------------------------------------
    gap_val = pct(al["best_val_acc"]) - pct(qv["best_val_acc"])
    gap_test = pct(al["test_acc"]) - pct(qv["test_acc"])
    extra = al["trainable_params"] - qv["trainable_params"]
    lines += ["", f"**Gap (all linear r = {config.ABLATION_RANK} minus query + value "
                  f"r = {config.ABLATION_MATCHED_QV_RANK}):** {gap_val:+.2f} points on validation, "
                  f"{gap_test:+.2f} points on test. The all-linear run has {extra:+,} trainable params "
                  f"({100 * extra / qv['trainable_params']:+.1f}%)."]

    # The parameter counts are close but not equal. Is the extra 12% the reason? The rank sweep already
    # answers that: query + value at r = 64 has far MORE parameters than the all-linear run.
    qv64 = find_lora_run(final_logs, "qv", 64)
    if qv64 is not None:
        lines.append(f"For comparison, query + value at r = 64 has {qv64['trainable_params']:,} trainable params "
                     f"({qv64['trainable_params'] / al['trainable_params']:.1f}x the all-linear run) and scores "
                     f"{pct(qv64['test_acc']):.2f}% on test.")

    full = next((g for g in final_logs if g["config"]["method"] == "full"), None)
    if full is not None:
        lines.append(f"Gap to full fine-tuning ({pct(full['test_acc']):.2f}% test): "
                     f"query + value r = {config.ABLATION_MATCHED_QV_RANK} "
                     f"{pct(qv['test_acc']) - pct(full['test_acc']):+.2f}, all linear r = {config.ABLATION_RANK} "
                     f"{pct(al['test_acc']) - pct(full['test_acc']):+.2f} points.")

    # ---- How noisy is that gap? ----------------------------------------------------------------------
    # One accuracy number has about +/-0.8 points of sampling error (std_err_pts). A DIFFERENCE of two
    # numbers adds both errors: sqrt(se1^2 + se2^2), about +/-1.1 points. That formula treats the two runs
    # as independent. They are scored on the SAME images, and two decent models tend to get the same easy
    # images right, so the true error of the difference is probably a bit smaller: +/-1.1 is cautious.
    # (The validation split also has 3,333 images, so the same n works for both splits.)
    se_val = math.hypot(std_err_pts(pct(qv["best_val_acc"])), std_err_pts(pct(al["best_val_acc"])))
    se_test = math.hypot(std_err_pts(pct(qv["test_acc"])), std_err_pts(pct(al["test_acc"])))
    lines += ["", f"**Noise:** single seed (0). One accuracy number has about "
                  f"+/-{std_err_pts(pct(qv['test_acc'])):.1f} points of sampling error (sqrt(p(1-p)/n), "
                  f"n = {TEST_SET_SIZE:,}). A difference of two numbers adds both: "
                  f"sqrt(se1^2 + se2^2) = +/-{se_test:.1f} points on test (+/-{se_val:.1f} on validation). "
                  f"That treats the two runs as independent; both are scored on the same images, so the real "
                  f"error of the difference is probably a bit smaller. It does not cover seed-to-seed "
                  f"variation, which a single seed cannot measure.",
              f"Test gap {gap_test:+.2f} = {gap_test / se_test:.1f}x its standard error; "
              f"validation gap {gap_val:+.2f} = {gap_val / se_val:.1f}x its standard error."]

    (RESULTS_DIR / "ablation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# =====================================================================================================
# 5. THE MAIN FIGURE: TEST ACCURACY vs. TRAINABLE PARAMETERS
# =====================================================================================================
# Colors (validated, colorblind-safe categorical palette; the first three slots) and chart ink.
SURFACE, TEXT, TEXT_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRIDLINE, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # slots 1-4


def human_count(x, _pos=None):
    """Axis label for a parameter count: 100000 -> '100K', 2000000 -> '2M'."""
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:g}K"
    return f"{x:g}"


def plot_rank_curve(final_logs, analysis, ablation_logs=()):
    # Sized for a 16:9 slide: large fonts so the figure is readable from the back of a classroom.
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Error bars on every test accuracy: +/-1 standard error from the finite test set (std_err_pts,
    # about +/-0.8 points). Drawn thin and behind the markers, in the same color as their point.
    def error_bar(x, y, color):
        ax.errorbar(x, y, yerr=std_err_pts(y), fmt="none", ecolor=color, elinewidth=1.5, capsize=4, zorder=2)

    # ---- LoRA: one line through the ranks, each point labeled with its rank ---------------------------
    lora = sorted((g for g in final_logs if g["config"]["method"] == "lora"), key=lambda g: g["config"]["rank"])
    if lora:
        xs = [g["trainable_params"] for g in lora]
        ys = [pct(g["test_acc"]) for g in lora]
        ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{METHOD_LABEL['lora']}, r = 1 ... 64", zorder=3)
        for g, x, y in zip(lora, xs, ys):
            error_bar(x, y, BLUE)
            # Label above-left of each point: the curve rises to the right, so this stays clear of the line.
            # The first point has no line to its left, so its label goes straight left (clear of r=2's label).
            first = g is lora[0]
            ax.annotate(f"r={g['config']['rank']}", (x, y), textcoords="offset points",
                        xytext=(-10, 0) if first else (-6, 7), va="center" if first else "baseline",
                        ha="right", fontsize=11, color=TEXT_2)

    # ---- The two baselines: a point at their real parameter count + a dotted horizontal line across ----
    # the whole plot, so every LoRA point can be compared with them by eye. Different marker shapes
    # (not color alone). Head-only sits at the far left -> label to its right; full fine-tuning sits at
    # the far right -> label to its left.
    for method, color, marker, dx, name in [("head", ORANGE, "s", 10, "head-only"),
                                            ("full", AQUA, "D", -10, "full fine-tuning")]:
        for g in final_logs:
            if g["config"]["method"] == method:
                x, y = g["trainable_params"], pct(g["test_acc"])
                ax.axhline(y, color=color, linewidth=1.5, linestyle=":", zorder=1)
                error_bar(x, y, color)
                ax.scatter(x, y, color=color, marker=marker, s=80,
                           edgecolors=SURFACE, linewidths=1.5, label=METHOD_LABEL[method], zorder=4)
                ax.annotate(f"{name}: {y:.1f}%", (x, y), textcoords="offset points", xytext=(dx, 9),
                            ha="left" if dx > 0 else "right", va="bottom", fontsize=11, color=TEXT_2)

    # ---- Placement ablation: one point, its own marker shape, NOT joined to the query + value line ----
    # (it is a different placement, not another rank on the same curve). Label to its right, between the
    # curve and the full fine-tuning line.
    al = find_lora_run(ablation_logs, config.ABLATION_TARGETS, config.ABLATION_RANK)
    if al is not None:
        x, y = al["trainable_params"], pct(al["test_acc"])
        error_bar(x, y, YELLOW)
        ax.scatter(x, y, color=YELLOW, marker="^", s=95, edgecolors=SURFACE, linewidths=1.5,
                   label=f"LoRA ({TARGETS_LABEL[config.ABLATION_TARGETS]}), r = {config.ABLATION_RANK}", zorder=4)
        ax.annotate(f"all linear layers, r={config.ABLATION_RANK}: {y:.1f}%", (x, y), textcoords="offset points",
                    xytext=(10, 0), ha="left", va="center", fontsize=11, color=TEXT_2)

    # ---- Flatten threshold: 2 points below r = 64 ------------------------------------------------------
    if analysis:
        flatten_rank, acc64, _ = analysis
        threshold = acc64 - config.FLATTEN_TOLERANCE_PTS
        ax.axhline(threshold, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.annotate(f"r = 64 minus {config.FLATTEN_TOLERANCE_PTS:g} pts (flatten point: r = {flatten_rank})",
                    (0.99, threshold), xycoords=("axes fraction", "data"), textcoords="offset points",
                    xytext=(0, -5), ha="right", va="top", fontsize=11, color=MUTED)

    # ---- Axes, labels, styling -------------------------------------------------------------------------
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(human_count))
    ax.margins(x=0.06, y=0.12)   # breathing room so no point or label touches the frame
    ax.set_xlabel("Trainable parameters (log scale)", color=TEXT_2, fontsize=13)
    ax.set_ylabel("Test accuracy (%)", color=TEXT_2, fontsize=13)
    ax.set_title("Test accuracy vs. trainable parameters: ViT-B/16 on FGVC-Aircraft (100 classes)",
                 color=TEXT, fontsize=14, loc="left", pad=44)
    ax.text(0, 1.025, "Single seed (0). Learning rate tuned on validation per method; LoRA reuses the rate tuned at "
                      "r = 8.\nError bars: ±1 standard error from the 3,333 test images (about ±0.8 points).",
            transform=ax.transAxes, fontsize=11, color=TEXT_2, va="bottom", linespacing=1.4)
    ax.grid(True, which="major", color=GRIDLINE, linewidth=0.6, zorder=0)
    ax.tick_params(colors=MUTED, labelcolor=TEXT_2, labelsize=11)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    # Center right: the empty area between the threshold line and the head-only line.
    ax.legend(frameon=False, fontsize=11, loc="center right", labelcolor=TEXT)

    fig.tight_layout()
    out = RESULTS_DIR / "rank_curve.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"figure written: {out}")


# =====================================================================================================
# 6. MAIN
# =====================================================================================================
def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    grid_logs = load_logs(GRID_DIR)
    if grid_logs:
        write_lr_grid_table(grid_logs)
    else:
        print(f"no grid runs in {GRID_DIR} yet")

    final_logs = load_logs(FINAL_DIR)
    ablation_logs = load_logs(ABLATION_DIR)
    if final_logs:
        print()
        analysis = write_results_table(final_logs)
        plot_rank_curve(final_logs, analysis, ablation_logs)
    else:
        print(f"no final runs in {FINAL_DIR} yet")

    if ablation_logs:
        print()
        write_ablation_table(ablation_logs, final_logs)
    else:
        print(f"no ablation run in {ABLATION_DIR} yet")


if __name__ == "__main__":
    main()
