import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

rows = list(csv.DictReader(open('/mnt/d/EEG-fNIRS/analysis/dual_reference_effects.csv', encoding='utf-8')))
for r in rows:
    r['delta'] = float(r['delta_pp'])
    r['win'] = float(r['subject_win_rate'])

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True)
refcolors = {'eegnet_v2':'#2c7fb8', 'fnirs_conv':'#e08214'}

for ax, ref, title in zip(axes, ['eegnet_v2','fnirs_conv'],
                          ['(a) vs EEG reference', '(b) vs fNIRS reference']):
    sub = [r for r in rows if r['reference']==ref]
    ax.axhline(0, color='0.55', lw=0.7)
    ax.axvline(0.5, color='0.55', lw=0.7, ls='--')
    for r in sub:
        ax.scatter(r['win'], r['delta'], s=22,
                   color=refcolors[ref], alpha=0.65, edgecolor='white', linewidth=0.4, zorder=3)
    # quadrant annotations
    ax.text(0.98, 0.97, 'large positive,\nparticipant-consistent', transform=ax.transAxes,
            ha='right', va='top', fontsize=6.2, color='#1b7837')
    ax.text(0.02, 0.03, 'negative, consistent', transform=ax.transAxes,
            ha='left', va='bottom', fontsize=6.2, color='#b2182b')
    ax.set_title(title, fontsize=8.5, loc='left')
    ax.set_xlabel('participant win rate (fraction positive)', fontsize=8)
    ax.set_xlim(-0.05, 1.05)
    ax.tick_params(labelsize=7.5)
    for spine in ('top','right'): ax.spines[spine].set_visible(False)

axes[0].set_ylabel('stratum delta macro-F1 (pp)', fontsize=8)
fig.text(0.5, 0.005, 'each point = one candidate x task x protocol stratum; points right of the dashed line are majority-positive across participants',
         ha='center', fontsize=6.6, color='0.35')
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = '/mnt/d/EEG-fNIRS/figures/fig05_winrate.pdf'
fig.savefig(out)
print('saved', out)
