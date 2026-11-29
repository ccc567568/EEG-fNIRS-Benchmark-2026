import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

rows = list(csv.DictReader(open('/mnt/d/EEG-fNIRS/stanet_work/bench/audit_20261122/evidence/own_eeg_p2.csv', encoding='utf-8')))
for r in rows:
    r['delta'] = float(r['macro_f1_delta_pp'])
    r['sig'] = float(r['p_bonferroni']) < 0.05
    r['key'] = r['model'].replace('_v2','')
# merge cross-host replicates (czc26/seeta same code_sig): average delta, OR significance
merged = {}
for r in rows:
    k = (r['task'], r['model'])
    if k in merged:
        m = merged[k]
        m['delta'] = (m['delta'] * m['n'] + r['delta']) / (m['n'] + 1)
        m['n'] += 1
        m['sig'] = m['sig'] or r['sig']
    else:
        merged[k] = dict(r, n=1)
rows = list(merged.values())

core_tasks = ['MA','MI','WG','NBACK']
other_tasks = ['HEFMI_N','HEFMI_P','DS7_ACT','DS7_FULL','DS7_MA','DS7_MI','DS7_NBACK','DS7_NBMA','DS7_PASS']

def build(tasklist):
    out = []
    for t in tasklist:
        sub = sorted([r for r in rows if r['task']==t], key=lambda r: r['delta'])
        for r in sub:
            out.append((t, r))
    return out

fig, axes = plt.subplots(1, 2, figsize=(7.9, 6.9))
xall = [r['delta'] for r in rows]
xlim = (min(xall)-3, max(xall)+3)

for ax, tasklist, title in zip(axes, [core_tasks, other_tasks],
                               ['(a) Shin tasks', '(b) HEFMI / ds007554 tasks']):
    data = build(tasklist)
    labels, ys, cur = [], [], 0
    y = 0
    positions = []
    groupcenters = {}
    for t, r in data:
        positions.append((y, t, r))
        groupcenters.setdefault(t, []).append(y)
        y += 1
    gap = 0
    yoff = 0
    yy = []
    seen_tasks = []
    ordered = []
    acc = 0
    for t in tasklist:
        sub = [(p,tt,r) for (p,tt,r) in positions if tt==t]
        ordered.extend(sub)
    ypos = {}
    yi = 0
    tickpos, ticklab = [], []
    for t in tasklist:
        members = [(p,tt,r) for (p,tt,r) in positions if tt==t]
        start = yi
        for (p, tt, r) in members:
            ypos[(id(r))] = yi
            ax.scatter([r['delta']], [yi], s=26,
                       facecolor='#1b7837' if r['delta']>0 and r['sig'] else '#b2182b' if r['delta']<0 and r['sig'] else 'white',
                       edgecolor='#1b7837' if r['delta']>0 else '#b2182b',
                       linewidth=1.0, zorder=3)
            tickpos.append(yi)
            ticklab.append('  ' + r['key'])
            yi += 1
        mid = (start + yi - 1) / 2
        ax.text(xlim[0]+0.5, mid, t, fontsize=7, fontweight='bold', color='0.25', va='center')
        yi += 0.9  # gap between tasks
    ax.axvline(0, color='0.4', lw=0.8)
    ax.set_yticks(tickpos)
    ax.set_yticklabels(ticklab, fontsize=5.9)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_title(title, fontsize=8.5, loc='left')
    ax.set_xlabel('fusion minus own-EEG-arm (pp macro-F1)', fontsize=8)
    ax.tick_params(axis='x', labelsize=7.5)
    ax.grid(axis='x', color='0.92', lw=0.5, zorder=0)
    for spine in ('top','right'): ax.spines[spine].set_visible(False)

handles = [Line2D([0],[0], marker='o', color='none', markerfacecolor='#1b7837', markeredgecolor='#1b7837', markersize=6, label='positive, Bonferroni sig.'),
           Line2D([0],[0], marker='o', color='none', markerfacecolor='#b2182b', markeredgecolor='#b2182b', markersize=6, label='negative, Bonferroni sig.'),
           Line2D([0],[0], marker='o', color='none', markerfacecolor='white', markeredgecolor='0.4', markersize=6, label='n.s.')]
fig.legend(handles=handles, fontsize=7, frameon=False, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = '/mnt/d/EEG-fNIRS/figures/fig03_p2_own_eeg_gains.pdf'
fig.savefig(out)
print('saved', out)
