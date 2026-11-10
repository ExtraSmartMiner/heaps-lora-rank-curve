"""
=====================================================================================================
plot_curves.py  --  PER-EPOCH TRAINING CURVES FOR THE FAILURE ANALYSIS
=====================================================================================================
WHAT IT READS
    runs/grid/*.json   learning-rate grid runs.
    runs/final/*.json  final runs (rank sweep + baselines).
    Every log stores one entry per epoch (train loss and accuracy, validation loss and accuracy,
    learning rate), so NO new training is needed.

WHAT IT WRITES
    results/lr_curves.png   validation accuracy per epoch for LoRA (query + value, r = 8) at the three
                            grid learning rates 1e-3, 3e-3 and 1e-2. Shows why 3e-3 was chosen and how
                            1e-2 collapsed to chance level.
    results/train_val_gap.png
                            train accuracy vs. validation accuracy per epoch for LoRA r = 1, 8, 64 and
                            full fine-tuning (final runs). Shows how much each one overfits the
                            3,334 training images.

Only train and validation numbers appear here. The final runs were also tested once, but no test
number is used in these figures.

Note on "train accuracy": train.py measures it DURING each epoch, on the augmented (randomly cropped
and flipped) training images, while the weights are still changing. It is not a separate clean pass
over the training set, so it slightly understates how well the model fits the training images.

RUN
    python plot_curves.py
=====================================================================================================
"""
import matplotlib
matplotlib.use("Agg")   # draw to a file, no window needed
import matplotlib.pyplot as plt

import config
# Reuse the log reader, the accuracy helper and the chart colors from summarize.py so both scripts
# read the logs the same way and the figures look like one set.
from summarize import (GRID_DIR, FINAL_DIR, RESULTS_DIR, load_logs, pct, lora_targets,
                       SURFACE, TEXT, TEXT_2, MUTED, GRIDLINE, AXIS, BLUE, ORANGE, AQUA)

NUM_CLASSES = 100   # FGVC-Aircraft variants; guessing at random scores 1 / 100 = 1%


def style_axes(ax):
    """Recessive grid and axes, same look as rank_curve.png."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRIDLINE, linewidth=0.6, zorder=0)
    ax.tick_params(colors=MUTED, labelcolor=TEXT_2, labelsize=11)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)


# =====================================================================================================
# FIGURE 1: THE LEARNING-RATE COLLAPSE (validation accuracy per epoch, LoRA r = 8, three learning rates)
# =====================================================================================================
def plot_lr_curves(grid_logs):
    runs = sorted((g for g in grid_logs
                   if g["config"]["method"] == "lora" and g["config"]["rank"] == config.TUNING_RANK
                   and lora_targets(g) == "qv"),
                  key=lambda g: g["config"]["lr"])
    if not runs:
        print(f"no LoRA r = {config.TUNING_RANK} grid runs in {GRID_DIR} yet")
        return

    # Sized for a 16:9 slide, with large fonts (same size as rank_curve.png).
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)

    top_run = max(runs, key=lambda g: g["best_val_acc"])

    # Fixed color order by learning rate (smallest first), so the color always means the same rate.
    for g, color in zip(runs, [BLUE, ORANGE, AQUA]):
        epochs = [e["epoch"] for e in g["epochs"]]
        val = [pct(e["val_acc"]) for e in g["epochs"]]
        lr = g["config"]["lr"]
        ax.plot(epochs, val, color=color, linewidth=2, marker="o", markersize=4,
                label=f"lr = {lr:g}", zorder=3)

        # Ring the best epoch: that is the checkpoint train.py keeps (chosen on validation).
        best_acc = pct(g["best_val_acc"])
        ax.scatter(g["best_epoch"], best_acc, s=70, facecolors=SURFACE, edgecolors=color,
                   linewidths=2, zorder=4)
        # Direct label in text ink (not the line color), next to the best epoch, placed so it does not
        # sit on another line: early peak -> down into the empty area under the curves, with a leader
        # line; highest curve -> above; any other -> below.
        arrow = None
        if g["best_epoch"] < 5:
            offset, ha, va = (25, -40), "left", "center"
            arrow = dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkB=6, relpos=(0, 0.5))
        elif g is top_run:
            offset, ha, va = (0, 9), "right", "bottom"
        else:
            offset, ha, va = (0, -22), "center", "top"
        ax.annotate(f"lr = {lr:g}: best {best_acc:.1f}% (epoch {g['best_epoch']})",
                    (g["best_epoch"], best_acc), textcoords="offset points", xytext=offset,
                    ha=ha, va=va, fontsize=11, color=TEXT_2, arrowprops=arrow)

    # Chance level: a model that guesses uniformly over 100 classes. Named in the legend, because the
    # collapsed run sits right on top of this line and a text label there would be unreadable.
    chance = 100.0 / NUM_CLASSES
    ax.axhline(chance, color=MUTED, linewidth=1, linestyle="--", zorder=1,
               label=f"chance ({chance:g}%: 1 of {NUM_CLASSES} classes)")

    ax.set_xticks(range(1, len(runs[0]["epochs"]) + 1))
    ax.set_ylim(0, 75)
    ax.margins(x=0.03, y=0.08)
    ax.set_xlabel("Epoch", color=TEXT_2, fontsize=13)
    ax.set_ylabel("Validation accuracy (%)", color=TEXT_2, fontsize=13)
    ax.set_title(f"LoRA (query + value, r = {config.TUNING_RANK}): validation accuracy per epoch "
                 "at three learning rates", color=TEXT, fontsize=14, loc="left", pad=28)
    ax.text(0, 1.02, "Validation split only, single seed (0). Circle = best epoch, the checkpoint that is kept.",
            transform=ax.transAxes, fontsize=11, color=TEXT_2)
    ax.legend(frameon=False, fontsize=11, loc="center right", labelcolor=TEXT)

    fig.tight_layout()
    out = RESULTS_DIR / "lr_curves.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"figure written: {out}")


# =====================================================================================================
# FIGURE 2: TRAIN VS. VALIDATION GAP (overfitting), one small panel per run
# =====================================================================================================
GAP_RANKS = [1, 8, 64]   # smallest, the flatten point, largest LoRA rank


def find_final_run(final_logs, method, rank=None):
    """The final run for one method (and, for LoRA, one rank on query + value). None if missing."""
    for g in final_logs:
        c = g["config"]
        if c["method"] == method and (method != "lora" or (c["rank"] == rank and lora_targets(g) == "qv")):
            return g
    return None


def plot_train_val_gap(final_logs):
    panels = [(f"LoRA r = {r}", find_final_run(final_logs, "lora", r)) for r in GAP_RANKS]
    panels.append(("Full fine-tuning", find_final_run(final_logs, "full")))
    panels = [(title, g) for title, g in panels if g is not None]
    if not panels:
        print(f"no final runs in {FINAL_DIR} yet")
        return

    # Small multiples: same axes in every panel, so the gaps can be compared by eye.
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), dpi=200, sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, (title, g) in zip(axes.flat, panels):
        style_axes(ax)
        epochs = [e["epoch"] for e in g["epochs"]]
        train = [pct(e["train_acc"]) for e in g["epochs"]]
        val = [pct(e["val_acc"]) for e in g["epochs"]]

        # Train is dashed and validation solid, so the two never depend on color alone.
        ax.plot(epochs, train, color=BLUE, linewidth=2, linestyle="--", label="train (augmented)", zorder=3)
        ax.plot(epochs, val, color=ORANGE, linewidth=2, label="validation", zorder=3)
        ax.fill_between(epochs, val, train, color=MUTED, alpha=0.12, linewidth=0, zorder=2)

        # The gap at the best epoch (the checkpoint train.py keeps, chosen on validation).
        b = g["best_epoch"]
        tr_b, va_b = pct(g["epochs"][b - 1]["train_acc"]), pct(g["epochs"][b - 1]["val_acc"])
        ax.vlines(b, va_b, tr_b, color=TEXT_2, linewidth=1, zorder=4)
        ax.scatter([b, b], [tr_b, va_b], s=30, color=[BLUE, ORANGE], edgecolors=SURFACE,
                   linewidths=1.5, zorder=5)
        ax.annotate(f"gap {tr_b - va_b:.1f} pts\n(epoch {b})", (b, (tr_b + va_b) / 2),
                    textcoords="offset points", xytext=(-6, 0), ha="right", va="center",
                    fontsize=11, color=TEXT_2)

        ax.set_title(f"{title}  ({g['trainable_params']:,} trainable params)", color=TEXT,
                     fontsize=12, loc="left")
        ax.set_ylim(0, 100)
        ax.set_xticks([1, 5, 10, 15, 20])

    for ax in axes[-1, :]:
        ax.set_xlabel("Epoch", color=TEXT_2, fontsize=12)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy (%)", color=TEXT_2, fontsize=12)

    fig.suptitle("Train vs. validation accuracy per epoch: how much each run overfits 3,334 training images",
                 color=TEXT, fontsize=14, x=0.01, ha="left")
    fig.text(0.01, 0.925, "Final runs, single seed (0). Train accuracy is measured during each epoch on "
             "augmented images.\nLine at the best epoch = the kept checkpoint.",
             fontsize=11, color=TEXT_2, ha="left", va="top", linespacing=1.4)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=11, loc="lower center", ncol=2, labelcolor=TEXT)

    fig.tight_layout(rect=(0, 0.05, 1, 0.89))
    out = RESULTS_DIR / "train_val_gap.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"figure written: {out}")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_lr_curves(load_logs(GRID_DIR))
    plot_train_val_gap(load_logs(FINAL_DIR))


if __name__ == "__main__":
    main()
