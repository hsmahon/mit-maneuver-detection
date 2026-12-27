"""Render Porto benchmark charts from the published tables scored from cached answers."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
COLORS = ("#0072B2", "#E69F00", "#009E73")


def table(report, heading):
    lines = (RESULTS / report).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {heading} |"))
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        yield [cell.strip() for cell in line.strip("|").split("|")]


def percent(cell):
    return float(cell.removesuffix("%"))


def format_axis(ax, title):
    ax.set_title(title, loc="left", weight="bold")
    ax.set(xlim=(0, 110), xticks=range(0, 101, 20), xlabel="Accuracy")
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def overall(ax, rows, title):
    names, values = zip(*rows)
    bars = ax.barh(names, [percent(value) for value in values], color=COLORS[0])
    ax.bar_label(bars, labels=values, padding=4)
    format_axis(ax, title)


def by_maneuver(ax, rows, labels, title):
    names, *series = zip(*rows)
    y = np.arange(len(names))
    height = 0.8 / len(labels)
    for i, (label, values, color) in enumerate(zip(labels, series, COLORS)):
        ax.barh(y + (i - (len(labels) - 1) / 2) * height,
                [percent(value) for value in values], height, label=label, color=color)
    ax.set_yticks(y, names)
    format_axis(ax, title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=len(labels), frameon=False)


def main():
    plt.switch_backend("Agg")
    real_report = "porto-few-shot-decisions.md"
    real = list(table(real_report, "Accuracy"))
    synthetic = list(table("porto-synthetic-few-shot-decisions.md", "Porto maneuver"))
    methods = {name: all_ for name, all_, *_ in table(real_report, "Method")}
    shots = ("0-shot", "1-shot", "3-shot")
    real_methods = (*(f"Decision model, {shot}" for shot in shots), "Rules", "Trained on Porto")
    synthetic_methods = ("Reconstructed nearest centre", "Synthetic 3-shot Decisions")
    real_title = f"Porto recordings ({int(real[0][1]):,} held out by pilot)"
    synthetic_title = f"Trimmed Porto clips ({synthetic[0][1]} clips, six classes)"

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), height_ratios=(2, 1), layout="constrained")
    overall(axes[0], [(name, methods[name]) for name in real_methods], real_title)
    overall(axes[1], list(zip(synthetic_methods, synthetic[0][2:])), synthetic_title)
    fig.savefig(RESULTS / "porto-benchmark-overall.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8, 9), height_ratios=(2, 1), layout="constrained")
    by_maneuver(axes[0], [(name, *scores) for name, _, *scores in real[4:]], shots, real_title)
    by_maneuver(axes[1], [(name, *scores) for name, _, *scores in synthetic[1:]],
                synthetic_methods, synthetic_title)
    fig.savefig(RESULTS / "porto-benchmark-by-maneuver.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
