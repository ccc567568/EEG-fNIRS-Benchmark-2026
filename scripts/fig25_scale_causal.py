"""fig25: within-family capacity curves (SCALE-01 causal sweep).

For each model family with a same-architecture tier ladder
(s / base / w / x) plots mean P2 macro-F1 vs n_params, one line per
family, one panel per sweep task. Reads runs_merged.jsonl — tier rows
appear once jobs_scale_sweep has run on czc26.

Outputs: stats/scale_causal.csv, figures/fig25_scale_causal.{pdf,svg,png}
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white",
})

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
MERGED = ROOT / "runs_merged.jsonl"
OUTCSV = ROOT / "stats" / "scale_causal.csv"
FIG = ROOT / "figures" / "fig25_scale_causal"

TASKS = ["DS7_MA", "HEFMI_P", "WG", "NBACK", "MA"]
PROTO = {"P2_session_aware", "P2_session"}

# family -> ordered tier names
FAMILIES = {
    "late_vote":   ["late_vote_s", "late_vote", "late_vote_w", "late_vote_x"],
    "early_concat": ["early_concat_s", "early_concat", "early_concat_w", "early_concat_x"],
    "attn_fusion": ["attn_fusion_s", "attn_fusion", "attn_fusion_w", "attn_fusion_x"],
    "cross_attn_v2": ["cross_attn_v2s", "cross_attn_v2", "cross_attn_v2w", "cross_attn_v2x"],
    "tsfnet_v2":   ["tsfnet_v2s", "tsfnet_v2", "tsfnet_v2w", "tsfnet_v2x"],
    "fnguide":     ["fnguide_s", "fnguide", "fnguide_w", "fnguide_x"],
    "pshare":      ["pshare_s", "pshare", "pshare_w", "pshare_x"],
}
ALL = {t for v in FAMILIES.values() for t in v}
FAM_COL = {"late_vote": "#315E91", "early_concat": "#4aa3c7",
           "attn_fusion": "#3a7d5c", "cross_attn_v2": "#7a5195",
           "tsfnet_v2": "#e07b39", "fnguide": "#c2372f",
           "pshare": "#5b6168"}
TIER_MARK = {"s": "v", "base": "o", "w": "s", "x": "^"}

agg = defaultdict(lambda: {"f1": [], "np": set()})
for l in open(MERGED, encoding="utf-8"):
    r = json.loads(l)
    if r.get("protocol") not in PROTO or r.get("task") not in TASKS:
        continue
    t, f = r.get("teacher"), r.get("test_macro_f1")
    if t not in ALL or f is None:
        continue
    a = agg[(r["task"], t)]
    a["f1"].append(float(f))
    if r.get("n_params"):
        a["np"].add(int(r["n_params"]))

rows = []
for (task, t), a in agg.items():
    if not a["np"]:
        continue
    rows.append({"task": task, "model": t,
                 "n_params": int(np.median(sorted(a["np"]))),
                 "f1": float(np.mean(a["f1"])), "n_runs": len(a["f1"])})

OUTCSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUTCSV, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["task", "model", "n_params", "f1", "n_runs"])
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (r["task"], r["model"])))
print(f"wrote {OUTCSV.name}: {len(rows)} model-task cells")

cell = {(r["task"], r["model"]): r for r in rows}
fig, axes = plt.subplots(1, len(TASKS), figsize=(2.4 * len(TASKS) + 1.4, 2.6),
                         sharey=True)
for ax, task in zip(axes, TASKS):
    for fam, tiers in FAMILIES.items():
        pts = [(cell[(task, t)]["n_params"], cell[(task, t)]["f1"])
               for t in tiers if (task, t) in cell]
        if len(pts) < 2:
            continue
        pts.sort()
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "-o", ms=3.5, lw=1.1, color=FAM_COL[fam], label=fam)
    ax.set_xscale("log")
    ax.set_title(task, fontsize=9)
    ax.set_xlabel("trainable params", fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)
    ax.tick_params(labelsize=7)
axes[0].set_ylabel("P2 macro-F1", fontsize=9)
axes[-1].legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.02, 0.5),
                frameon=False)
fig.suptitle("Within-family capacity curves (session-held-out)", fontsize=10, y=1.02)
fig.tight_layout()
for ext in ("pdf", "svg", "png"):
    fig.savefig(f"{FIG}.{ext}", dpi=300 if ext == "png" else None,
                bbox_inches="tight")
print(f"wrote {FIG.name}.*")
