"""Fig 23 -- fusion vs own-EEG-arm Wilcoxon forest (final ledger).

Per candidate x task cell: x = mean paired delta (fusion - own EEG arm, pp),
dot colour = direction & significance; horizontal rule = +/- std of
participant deltas where computable (else none). Cells grouped by task
(rows in fixed task order), sorted within task by delta.

Data: stats/wilcoxon_fusion_vs_eegonly.csv (50 cells, participant-paired
Wilcoxon, subject-level means over disjoint fold grids).
"""
import csv, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
sys.path.insert(0, str(ROOT / "scripts"))
from model_names import disp
CSV = ROOT / "stats" / "wilcoxon_fusion_vs_eegonly.csv"
OUT = ROOT / "figures"

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'text.usetex': False, 'font.size': 9,
                     'axes.labelsize': 9, 'axes.titlesize': 10, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': .8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                     'axes.unicode_minus': False, 'savefig.facecolor': 'white'})

C_POS = '#1B7837'   # fusion significantly better
C_NEG = '#A50F15'   # fusion significantly worse
C_NS  = '#888888'
TASKS = ['MA', 'MI', 'WG', 'DSR', 'NBACK']

rows = [r for r in csv.DictReader(open(CSV, encoding='utf-8'))]
for r in rows:
    r['delta'] = float(r['delta']); r['p'] = float(r['wilcoxon_p'])
    r['sig'] = 'pos' if (r['delta'] > 0 and r['p'] < 0.05) else \
               'neg' if (r['delta'] < 0 and r['p'] < 0.05) else 'ns'

# ---- layout: task blocks, rows sorted by delta within each block ----
ypos, labels, deltas, sigs, ns = [], [], [], [], []
y = 0
bounds = []
for t in TASKS:
    cells = sorted([r for r in rows if r['task'] == t], key=lambda r: r['delta'])
    if not cells:
        continue
    start = y
    for r in cells:
        labels.append(disp(r['model']))
        deltas.append(r['delta']); sigs.append(r['sig']); ns.append(int(r['n_paired_subjects']))
        ypos.append(y); y += 1
    bounds.append((start - 0.5, y - 0.5, t))
    y += 1  # blank row between task blocks

fig, ax = plt.subplots(figsize=(6.6, 0.42 * y + 1.3))
for s_ in ('top', 'right'):
    ax.spines[s_].set_visible(False)
ax.tick_params(direction='out', length=3, width=.8)
ax.grid(axis='x', ls=':', lw=.5, color='#DDDDDD', zorder=0)
ax.axvline(0, color='black', lw=.9, zorder=1)

# task separators + labels
for lo, hi, t in bounds:
    ax.axhline(hi + 0.5, color='#CCCCCC', lw=.7)
    ax.text(ax.get_xlim()[0], (lo + hi) / 2, t, rotation=90, ha='right',
            va='center', fontsize=8, color='#555555')

cmap = {'pos': C_POS, 'neg': C_NEG, 'ns': C_NS}
for yy, d, s in zip(ypos, deltas, sigs):
    ax.plot(d, yy, marker='o', ms=5.5, mfc=cmap[s], mec='black', mew=.5, zorder=3)

ax.set_yticks(ypos)
ax.set_yticklabels(labels, fontsize=7.5)
ax.set_ylim(-1.2, y + 0.2)
ax.set_xlabel('fusion $-$ own EEG arm (pp), participant-paired Wilcoxon')
ax.set_title('Own-architecture EEG-arm deltas by task (final ledger)')

leg = [Line2D([], [], marker='o', color='w', mfc=C_POS, mec='black', ms=6, label='fusion better (p<.05)'),
       Line2D([], [], marker='o', color='w', mfc=C_NEG, mec='black', ms=6, label='fusion worse (p<.05)'),
       Line2D([], [], marker='o', color='w', mfc=C_NS, mec='black', ms=6, label='n.s.')]
ax.legend(handles=leg, loc='upper center', bbox_to_anchor=(0.5, -0.09),
          ncol=3, frameon=False, handletextpad=.4, columnspacing=1.2)

for suf in ('pdf', 'svg', 'png'):
    fig.savefig(OUT / f'fig23_fusion_vs_eegarm.{suf}', dpi=300,
                facecolor='white', bbox_inches='tight')
plt.close(fig)

npos = sum(1 for r in rows if r['sig'] == 'pos')
nneg = sum(1 for r in rows if r['sig'] == 'neg')
print(f'saved fig23_fusion_vs_eegarm.* | cells={len(rows)} pos={npos} neg={nneg} ns={len(rows)-npos-nneg}')
