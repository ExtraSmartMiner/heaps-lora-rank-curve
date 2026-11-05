"""
=====================================================================================================
plot_curves.py  --  PER-EPOCH TRAINING CURVES FOR THE FAILURE ANALYSIS
=====================================================================================================
WHAT IT READS
    runs/grid/*.json   learning-rate grid runs. Every log stores one entry per epoch (train loss and
                       accuracy, validation loss and accuracy, learning rate), so NO new training is needed.

WHAT IT WRITES
    results/lr_curves.png   validation accuracy per epoch for LoRA (query + value, r = 8) at the three
                            grid learning rates 1e-3, 3e-3 and 1e-2. Shows why 3e-3 was chosen and how
                            1e-2 collapsed to chance level.

Only the validation split appears here (the grid never touches test).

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
from summarize import (GRID_DIR, RESULTS_DIR, load_logs, pct, lora_targets,
                       SURFACE, TEXT, TEXT_2, MUTED, GRIDLINE, AXIS, BLUE, ORANGE, AQUA)

NUM_CLASSES = 100   # FGVC-Aircraft variants; guessing at random scores 1 / 100 = 1%


def style_axes(ax):
    """Recessive grid and axes, same look as rank_curve.png."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRIDLINE, linewidth=0.6, zorder=0)
    ax.tick_params(colors=MUTED, labelcolor=TEXT_2, labelsize=8)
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

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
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
            offset, ha, va = (0, -10), "center", "top"
        ax.annotate(f"lr = {lr:g}: best {best_acc:.1f}% (epoch {g['best_epoch']})",
                    (g["best_epoch"], best_acc), textcoords="offset points", xytext=offset,
                    ha=ha, va=va, fontsize=8, color=TEXT_2, arrowprops=arrow)

    # Chance level: a model that guesses uniformly over 100 classes. Named in the legend, because the
    # collapsed run sits right on top of this line and a text label there would be unreadable.
    chance = 100.0 / NUM_CLASSES
    ax.axhline(chance, color=MUTED, linewidth=1, linestyle="--", zorder=1,
               label=f"chance ({chance:g}%: 1 of {NUM_CLASSES} classes)")

    ax.set_xticks(range(1, len(runs[0]["epochs"]) + 1))
    ax.set_ylim(0, 75)
    ax.margins(x=0.03, y=0.08)
    ax.set_xlabel("Epoch", color=TEXT_2)
    ax.set_ylabel("Validation accuracy (%)", color=TEXT_2)
    ax.set_title(f"LoRA (query + value, r = {config.TUNING_RANK}): validation accuracy per epoch "
                 "at three learning rates", color=TEXT, fontsize=11, loc="left", pad=22)
    ax.text(0, 1.02, "Validation split only, single seed (0). Circle = best epoch, the checkpoint that is kept.",
            transform=ax.transAxes, fontsize=8.5, color=TEXT_2)
    ax.legend(frameon=False, fontsize=8.5, loc="center right", labelcolor=TEXT)

    fig.tight_layout()
    out = RESULTS_DIR / "lr_curves.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"figure written: {out}")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_lr_curves(load_logs(GRID_DIR))


if __name__ == "__main__":
    main()
