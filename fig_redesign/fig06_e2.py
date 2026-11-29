import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open('/mnt/d/EEG-fNIRS/analysis/paper_analysis.json', encoding='utf-8'))
e2 = d['E2_illustrations']

# realized train contamination per task per nominal level (hash-verified split audit)
realized = {
    'MA':      {0.0: 0.0, 0.3: 0.15, 0.7: 0.35},
    'MI':      {0.0: 0.0, 0.3: 0.15, 0.7: 0.35},
    'HEFMI_P': {0.0: 0.0, 0.3: 0.19, 0.7: 0.48},
}
COL = {'MA': '#08519c', 'MI': '#e07b39', 'HEFMI_P': '#3a7d5c'}
LBL = {'MA': 'MA', 'MI': 'MI', 'HEFMI_P': 'HEFMI-P'}
# label vertical offsets (points) to avoid collisions, per task per level-index
OFF = {'MA': (0, 7), 'MI': (0, -11), 'HEFMI_P': (0, 7)}

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'stix',
                     'axes.unicode_minus': False, 'savefig.facecolor': 'white'})

fig, ax = plt.subplots(figsize=(4.9, 3.4))

for blk in e2:
    task = blk['task']
    pts = {}
    ses = {}
    for lev in blk['levels']:
        rho = lev['rho']; st = lev['stats']
        pts[rho] = st['mean'] * 100
        se = st['sd_between_subjects'] * 100 / np.sqrt(st['subjects'])
        ses[rho] = 1.96 * se
    rhos = sorted(pts)
    ys = [pts[r] for r in rhos]
    lo = [pts[r] - ses[r] for r in rhos]
    hi = [pts[r] + ses[r] for r in rhos]
    c = COL[task]
    ax.fill_between(rhos, lo, hi, color=c, alpha=0.13, zorder=1, lw=0)
    ax.plot(rhos, ys, '-o', color=c, ms=5, lw=1.8, zorder=3, label=LBL[task])
    for x, y in zip(rhos, ys):
        dx, dy = OFF[task]
        ax.annotate('%.1f' % y, (x, y), textcoords='offset points', xytext=(dx, dy),
                    ha='center', fontsize=7.2, color=c, zorder=4,
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.75))

# x ticks: nominal rho with realized contamination range as second row
xt = [0.0, 0.3, 0.7]
ax.set_xticks(xt)
ax.set_xticklabels(['0', '0.3', '0.7'], fontsize=8.5)
real_rows = {r: sorted(set(realized[t][r] for t in realized)) for r in xt}
for r in xt:
    vals = real_rows[r]
    txt = '0' if r == 0.0 else ('%.2f' % vals[0] if len(vals) == 1 else '%.2f-%s' % (vals[0], ('%.2f' % vals[-1])[1:]))
    ax.annotate(txt, (r, 0), xycoords=('data', 'axes fraction'),
                xytext=(0, -22), textcoords='offset points', ha='center',
                fontsize=7, color='0.45')
ax.annotate('realized', (xt[len(xt)-1], 0), xycoords=('data', 'axes fraction'),
            xytext=(26, -22), textcoords='offset points', ha='left',
            fontsize=7, color='0.45', style='italic')
ax.set_xlabel('nominal dependency level $\\rho$ (train-side dial)', fontsize=9, labelpad=28)
ax.set_ylabel('P2 macro-F1 (%)', fontsize=9)
ax.set_ylim(45, 102)
ax.set_xlim(-0.06, 0.78)
ax.grid(axis='y', color='0.92', lw=0.5, zorder=0)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(loc='lower right', fontsize=8, frameon=False, title='task', title_fontsize=8)
ax.tick_params(labelsize=8)

fig.tight_layout()
out = '/mnt/d/EEG-fNIRS/figures/fig06_e2_nominal_dependency.pdf'
fig.savefig(out, bbox_inches='tight')
print('saved', out)
