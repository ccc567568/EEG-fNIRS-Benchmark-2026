import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

rows = list(csv.DictReader(open('/mnt/d/EEG-fNIRS/stanet_work/bench/audit_20261122/evidence/aq1_probe_gain_cross.csv', encoding='utf-8')))
for r in rows:
    for k in ('gain_pp','cost_fnirs_zero_pp','cost_fnirs_shuffle_pp','cost_eeg_pp'):
        r[k] = float(r[k])

def family(task):
    if task.startswith('DS7'): return 'ds007554'
    if task.startswith('HEFMI'): return 'HEFMI'
    return 'Shin'
famcolors = {'Shin':'#2c7fb8','HEFMI':'#e08214','ds007554':'#8073ac'}

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={'width_ratios':[1.15,1]})

ax = axes[0]
ax.axhline(0, color='0.55', lw=0.7, zorder=1)
ax.axvline(2, color='0.85', lw=0.7, ls='--', zorder=1)
xmax = max(r['cost_fnirs_zero_pp'] for r in rows) * 1.12
for r in rows:
    ax.scatter(r['cost_fnirs_zero_pp'], r['gain_pp'], s=26, color=famcolors[family(r['task'])],
               alpha=0.8, edgecolor='white', linewidth=0.4, zorder=3)
labels = []
ma_rows = sorted([r for r in rows if r['task']=='MA'], key=lambda r:-r['gain_pp'])
nb_rows = sorted([r for r in rows if r['task']=='NBACK'], key=lambda r:r['gain_pp'])
wg = sorted([r for r in rows if r['task']=='WG'], key=lambda r:r['gain_pp'])
if ma_rows: labels.append(ma_rows[0])
if nb_rows: labels.append(nb_rows[0])
if wg: labels.append(wg[0])
labels.append(max(rows, key=lambda r: r['gain_pp']))
seen = set()
for r in labels:
    key = (round(r['cost_fnirs_zero_pp'],1), round(r['gain_pp'],1))
    if key in seen: continue
    seen.add(key)
    ax.annotate(r['task'] + '\n' + r['model'].replace('_v2',''),
                (r['cost_fnirs_zero_pp'], r['gain_pp']),
                textcoords='offset points', xytext=(6,4), fontsize=5.6, color='0.25')
ax.set_xlim(-1, xmax)
ax.set_xlabel('fNIRS-removal cost (pp macro-F1)', fontsize=7.5)
ax.set_ylabel('fusion minus own-EEG-arm gain (pp)', fontsize=7.5)
ax.set_title('(a) gain tracks rider-modality cost,\nnot joint necessity', fontsize=8, loc='left')
ax.text(0.03, 0.97, 'Spearman rho = 0.35, p = 0.007 (n = 59)', transform=ax.transAxes,
        fontsize=6.8, va='top', color='0.2',
        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.8', lw=0.5))
ax.tick_params(labelsize=7)
handles = [Line2D([0],[0], marker='o', color='none', markerfacecolor=c, markersize=5.5, label=l)
           for l,c in [('Shin MA/MI/WG/NBACK','#2c7fb8'),('HEFMI','#e08214'),('ds007554','#8073ac')]]
ax.legend(handles=handles, fontsize=6.3, frameon=False, loc='lower right', handletextpad=0.2)

axb = axes[1]
rng = np.random.default_rng(0)
core = ['MA','MI','WG','NBACK','HEFMI_N','HEFMI_P','DS7_FULL']
core = [t for t in core if any(r['task']==t for r in rows)]
order = sorted(core, key=lambda t: -np.median([r['cost_fnirs_zero_pp'] for r in rows if r['task']==t]))
ypos = {t:i for i,t in enumerate(order)}
xmaxb = max(r['cost_fnirs_zero_pp'] for r in rows)
for t in order:
    vals = [(r['cost_fnirs_zero_pp'], r['gain_pp']) for r in rows if r['task']==t]
    y = ypos[t]
    for v,g in vals:
        axb.scatter(v, y+rng.uniform(-0.14,0.14), s=16,
                    color='#1b7837' if g>0 else '#b2182b' if g<0 else '0.5',
                    alpha=0.75, edgecolor='none', zorder=3)
    med = float(np.median([v for v,_ in vals]))
    axb.plot([med,med],[y-0.3,y+0.3], color='black', lw=1.4, zorder=4)
    axb.text(xmaxb*1.03, y, '%.1f' % med, va='center', fontsize=6.8, color='0.25')
axb.set_yticks(list(ypos.values()))
axb.set_yticklabels(order, fontsize=7)
axb.invert_yaxis()
axb.set_xlim(-1, xmaxb*1.18)
axb.set_xlabel('fNIRS-removal cost (pp)', fontsize=7.5)
axb.set_title('(b) per-task cost distribution\n(bar = median; green/red = gain sign)', fontsize=8, loc='left')
axb.tick_params(labelsize=7)

for spine in ('top','right'):
    for a in axes: a.spines[spine].set_visible(False)
fig.tight_layout()
out = '/mnt/d/EEG-fNIRS/figures/fig27_probe_gain.pdf'
fig.savefig(out)
print('saved', out)
