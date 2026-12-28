"""Draws the README figures. Run from the repository root: python docs/figures/make_figures.py"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "images"
sys.path.insert(0, str(ROOT / "analysis"))
from sensor_placement import ZONES, rank_pairs  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, REST = "#257de0", "#f47230", "#b6d5f8"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def sensor_placement():
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, minutes in zip(axes, (5, 30, 120)):
        ranked = rank_pairs(minutes)[::-1]
        names = [f"{ZONES[a]} and {ZONES[b]}" for (a, b), _ in ranked]
        values = [v for _, v in ranked]
        colors = [BLUE if pair == (1, 2) else REST for pair, _ in ranked]
        ax.barh(names, values, color=colors, height=0.6)
        for y, v in enumerate(values):
            ax.text(v + max(values) * 0.02, y, f"{v:.3g}", va="center", fontsize=9)
        ax.set_xlim(0, max(values) * 1.18)
        ax.set_title(f"{minutes} minutes")
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
    fig.supxlabel("Smallest eigenvalue of the observability Gramian, in seconds. Larger is better.",
                  fontsize=9, color=MUTED)
    fig.tight_layout()
    save(fig, "sensor-placement.png")


def soft_sensor():
    # Report C601, Table 5.8 and Section 5.4. Model: residual XGBoost, P1 and P3 in, P2 and P4 out.
    rows = [("Validation, 13 Nov\nP2, room in use", 0.286, 0.233), ("Validation, 13 Nov\nP4, room in use", 0.197, 0.281),
            ("Test, 14 to 16 Nov\nP2, mostly empty", 0.050, 0.070), ("Test, 14 to 16 Nov\nP4, mostly empty", 0.046, 0.059)]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9, 3.5))
    for shift, column, color, label in ((-0.19, 1, BLUE, "Residual XGBoost"), (0.19, 2, ORANGE, "Baseline: mean of the two inputs plus offset")):
        values = [r[column] for r in rows]
        ax.bar(x + shift, values, 0.35, color=color, label=label)
        for xi, v in zip(x + shift, values):
            ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylabel("Mean absolute error (°C)")
    ax.set_ylim(0, 0.34)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "soft-sensor-error.png")


def occupancy():
    d = pd.read_csv(ROOT / "estimator/reports/occupancy_test_predictions.csv.gz")
    d = d[d["model_id"] == "occ__N01_0__xgboost"] if "model_id" in d else d
    labels = ["low", "medium", "high"]
    truth = next(c for c in d if "actual" in c or "true" in c)
    pred = next(c for c in d if "predict" in c)
    counts = pd.crosstab(d[truth], d[pred]).reindex(index=labels, columns=labels, fill_value=0).to_numpy()
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#84b9f3", "#0e3d7e"]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{share[i, j]:.0%}\n({counts[i, j]:,})", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Simulated class")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "occupancy-confusion.png")


def recordings():
    day = "20261022"
    frames = {n: pd.read_csv(ROOT / f"data/measurements/{n}/{day}.CSV", comment="#") for n in ("N01", "N02")}
    fig, ax = plt.subplots(figsize=(9, 3.3))
    colors = {"N01 channel 0": "#257de0", "N01 channel 1": "#f47230", "N02 channel 0": "#00b894", "N02 channel 1": "#f2a600"}
    for node, d in frames.items():
        d = d[d.epoch > 0]
        time = pd.to_datetime(d.epoch, unit="s", utc=True).dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
        for ch in (0, 1):
            ax.plot(time, d[f"t{ch}"].where(d[f"q{ch}"] == 0), lw=1.4, color=colors[f"{node} channel {ch}"], label=f"{node} channel {ch}")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_ylabel("Air temperature (°C)")
    ax.set_xlabel("22 to 23 October 2026, local time")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    save(fig, "four-channels-one-day.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sensor_placement()
    soft_sensor()
    occupancy()
    recordings()
