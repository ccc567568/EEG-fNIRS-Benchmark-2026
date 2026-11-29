"""E2/R2 own-EEG dose-response matrix figure.
Rows = tasks (MA, MI); columns = fusion models present in the CSV (3 now, 4 once
caal_v2 rows are synced). Each panel: multimodal (solid) vs own-EEG arm (dashed)
mean macro-F1 across rho = {0, 0.3, 0.7} with 95% CI bands over subject-seed pairs;
slope-difference annotation per panel.

Input:  docs/e2_owneeg_doseresponse.csv  (cols: model,task,rho,seed,subject,f1_mm,f1_eeg,delta,sha_match)
Output: figures/fig_e2_owneeg_matrix.{pdf,png,svg}

Regeneration after caal sync is a single command:
    python3 scripts/fig_e2_4model_matrix.py
"""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
CSV = ROOT / "docs" / "e2_owneeg_doseresponse.csv"
OUT = ROOT / "figures"

MODEL_ORDER = ['early_concat', 'attn_fusion', 'cross_attn_v2', 'caal_v2']
DISP = {'early_concat': 'EarlyConcat', 'attn_fusion': 'AttnFusion',
        'cross_attn_v2': 'CrossAttn-v2', 'caal_v2': 'CAAL-v2'}
CMM = '#08519c'   # multimodal
CEG = '#c05a2e'   # own-EEG arm

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'stix',
                     'axes.unicode_minus': False, 'savefig.facecolor': 'white',
                     'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7})

rows = list(csv.DictReader(CSV.open(encoding='utf-8-sig')))
tasks = sorted(set(r['task'] for r in rows))
models = [m for m in MODEL_ORDER if any(r['model'] == m for r in rows)]
rhos = sorted(set(float(r['rho']) for r in rows))

# paired slope-difference statistics from the companion file, if present
slope_p = {}
stats_file = ROOT / "docs" / "e2_paired_stats.txt"
if stats_file.exists():
    for line in stats_file.read_text(encoding='utf-8', errors='replace').splitlines():
        # tolerant parse: lines containing model task slopediff p
        parts = line.split()
        for m in MODEL_ORDER:
            if m in line:
                for t in tasks:
                    if t in parts or (' %s ' % t) in line:
                        for tok in parts:
                            if tok.startswith('p'):
                                try:
                                    slope_p[(m, t)] = line.strip()
                                except Exception:
                                    pass

def cell_stats(model, task, rho):
    mm, ee = [], []
    for r in rows:
        if r['model'] == model and r['task'] == task and abs(float(r['rho']) - rho) < 1e-9:
            mm.append(float(r['f1_mm']))
            ee.append(float(r['f1_eeg']))
    if not mm:
        return None
    mm, ee = np.array(mm), np.array(ee)
    return mm, ee

nmod = len(models)
fig, axes = plt.subplots(len(tasks), nmod, figsize=(2.05 * nmod + 0.9, 2.0 * len(tasks) + 0.7),
                         sharex=True, squeeze=False)

for j, m in enumerate(models):
    for i, t in enumerate(tasks):
        ax = axes[i][j]
        for arm, col, ls, lab in [('mm', CMM, '-', 'multimodal'), ('eeg', CEG, '--', 'own-EEG')]:
            ys, lo, hi = [], [], []
            for rho in rhos:
                cs = cell_stats(m, t, rho)
                if cs is None:
                    ys.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                    continue
                arr = cs[0] if arm == 'mm' else cs[1]
                ys.append(arr.mean() * 100)
                se = arr.std(ddof=1) * 100 / np.sqrt(len(arr))
                lo.append(arr.mean() * 100 - 1.96 * se)
                hi.append(arr.mean() * 100 + 1.96 * se)
            ax.fill_between(rhos, lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(rhos, ys, ls + 'o', color=col, ms=3.5, lw=1.5,
                    label=lab if (i == 0 and j == 0) else None)
        # slope difference annotation
        cs0, cs7 = cell_stats(m, t, rhos[0]), cell_stats(m, t, rhos[-1])
        if cs0 and cs7:
            sd = (cs7[0].mean() - cs0[0].mean()) - (cs7[1].mean() - cs0[1].mean())
            ax.annotate('$\\Delta$slope %+.2f' % sd, (0.05, 0.93), xycoords='axes fraction',
                        fontsize=6.6, va='top', color='0.25')
        if i == 0:
            ax.set_title(DISP.get(m, m), fontsize=8)
        if i == len(tasks) - 1:
            ax.set_xlabel('nominal $\\rho$')
        if j == 0:
            ax.set_ylabel('%s macro-F1 (%%)' % t)
        ax.set_xticks(rhos)
        ax.grid(alpha=0.25, lw=0.4)
        ax.tick_params(length=2)

handles, labels = axes[0][0].get_legend_handles_labels()
if handles:
    fig.legend(handles, labels, loc='upper right', frameon=False,
               bbox_to_anchor=(0.99, 0.995), ncol=2)
fig.tight_layout(rect=(0, 0, 0.98, 0.97))
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / ('fig_e2_owneeg_matrix.' + ext), dpi=300)
print('models plotted:', models, '| tasks:', tasks)
print('written to', OUT / 'fig_e2_owneeg_matrix.pdf')
