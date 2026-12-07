"""Make Fig. 1 of the final report from the result files written by notebooks/03_unet_crops.ipynb.

Panel (a): mean recall per test filament, grouped into four equal groups by filament width (the same quartile
grouping as section 11 of notebook 03 and recall_by_width.csv). Panel (b): validation Dice after every epoch.

Every number is read from results_<run>.json; nothing is typed in by hand. The script looks for each run's file
in outputs/ and in results/<run>/, so it works with the files as they are laid out in this repository.

Usage (from the repository root):
    python scripts/make_report_figures.py                  # writes figures/results_fig.pdf and .png
    python scripts/make_report_figures.py --out report/figures --check
--check also prints the recall-by-width table, so it can be compared with RESULTS.md.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Runs shown in the figure, in this order, with the label used in the report.
RUNS = [
    ("resized_512", "U-Net, resized"),
    ("crops_2048", "U-Net, crops"),
    ("unetpp_crops_2048", "UNet++, crops"),
    ("deeplabv3p_crops_2048", "DeepLabV3+, crops"),
    ("flatunet_crops_2048", "Flat U-Net, crops"),
]
# Categorical colours in a fixed order (checked for colour-vision deficiency), plus a marker per run so the
# lines can be told apart without colour.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]


def find_result(run, roots):
    """Path of results_<run>.json under any of the root folders (outputs/ or results/<run>/)."""
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", f"results_{run}.json"), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"results_{run}.json not found under {roots}")


def recall_by_width(results):
    """Mean per-filament recall in four width groups, as in section 11 of notebook 03.

    The group edges are the width quartiles of the first run's test annotations (the notebook uses the first run
    as well). Widths depend only on the ground truth, so every run has the same filaments and the same edges."""
    tables = {name: pd.DataFrame(r["test_annotations"]) for name, r in results.items()}
    ref = next(iter(tables.values()))
    edges = np.quantile(ref["width_px"], [0, 0.25, 0.5, 0.75, 1.0])
    edges[0], edges[-1] = 0, np.inf
    labels = [f"<{edges[1]:.1f}", f"{edges[1]:.1f}-{edges[2]:.1f}", f"{edges[2]:.1f}-{edges[3]:.1f}",
              f">{edges[3]:.1f}"]
    out = {}
    for name, t in tables.items():
        groups = pd.cut(t["width_px"], edges, labels=labels, right=False)
        out[name] = t.groupby(groups, observed=False)["recall"].mean()
    table = pd.DataFrame(out)
    table.insert(0, "filaments", ref.groupby(pd.cut(ref["width_px"], edges, labels=labels, right=False),
                                             observed=False).size())
    missed = {name: float((t["recall"] == 0).mean()) for name, t in tables.items()}
    return table, labels, missed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", default=["outputs", "results"],
                    help="folders searched for results_<run>.json (default: outputs results)")
    ap.add_argument("--out", default="figures", help="output folder (default: figures)")
    ap.add_argument("--check", action="store_true", help="print the numbers behind the figure")
    args = ap.parse_args()

    results, labels_by_run = {}, {}
    for run, label in RUNS:
        path = find_result(run, args.roots)
        with open(path) as f:
            results[run] = json.load(f)
        labels_by_run[run] = label
        print(f"{run:24s} <- {path}")

    table, groups, missed = recall_by_width(results)
    if args.check:
        print("\nMean recall per test filament by width at 2048 px:")
        print(table.round(3).to_string())
        print("\nFilaments missed completely:", {k: f"{v:.1%}" for k, v in missed.items()})
        print("\nValidation Dice per epoch:")
        for run in results:
            print(f"  {run:24s}", [round(v, 3) for v in results[run]["hist"]["val_dice"]])

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#888", "xtick.color": "#444",
                         "ytick.color": "#444"})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))

    # (a) recall by width: grouped bars, baseline at zero
    x, w = np.arange(len(groups)), 0.16
    for i, run in enumerate(results):
        ax[0].bar(x + (i - (len(results) - 1) / 2) * w, table[run].values, w * 0.88, color=COLORS[i],
                  label=labels_by_run[run], edgecolor="white", linewidth=0.6)
    ax[0].set_xticks(x, groups)
    ax[0].set_xlabel("filament width at 2048 (px)")
    ax[0].set_ylabel("mean recall per filament")
    ax[0].set_ylim(0, 0.8)
    ax[0].set_title("(a) Recall by filament width (test)", fontsize=8.5, loc="left")
    ax[0].yaxis.grid(True, color="#e5e5e5", linewidth=0.6)
    ax[0].set_axisbelow(True)

    # (b) validation Dice per epoch (threshold 0.5 against the 2048 masks, as logged during training)
    for i, run in enumerate(results):
        vd = results[run]["hist"]["val_dice"]
        ax[1].plot(range(1, len(vd) + 1), vd, color=COLORS[i], marker=MARKERS[i], ms=3, lw=1.4,
                   label=labels_by_run[run])
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("validation Dice (thr. 0.5)")
    ax[1].set_ylim(0.2, 0.72)
    ax[1].set_title("(b) Validation Dice per epoch", fontsize=8.5, loc="left")
    ax[1].yaxis.grid(True, color="#e5e5e5", linewidth=0.6)

    handles, labels = ax[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(results), frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    os.makedirs(args.out, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(args.out, f"results_fig.{ext}")
        fig.savefig(path, dpi=150)
        print("wrote", path)


if __name__ == "__main__":
    main()
