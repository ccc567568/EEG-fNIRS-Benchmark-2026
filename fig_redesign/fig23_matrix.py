# Rebuild fig23: fusion - own-EEG-arm deltas as a compact model x task
# significance matrix. Input: analysis/frozen_own_eeg_p2.csv (frozen ledger,
# 149 non-clock strata; significance = participant-bootstrap 95% CI excludes zero).
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROWS = [r for r in csv.DictReader(open(r'/mnt/d/EEG-fNIRS/analysis/frozen_own_eeg_p2.csv', encoding='utf-8'))
        if r['clock'] != 'True']

DISP = {'early_concat': 'EarlyConcat', 'late_vote': 'LateVote', 'attn_fusion': 'AttnFusion',
        'cross_attn_v2': 'CrossAttn-v2', 'sta_net_v2': 'STA-Net', 'dygfn_v2': 'DyGFN',
        'mstfdn_v2': 'MSTFDN', 'caal_v2': 'CAAL', 'deepsync_v2': 'DeepSyncNet', 'efnet_v2': 'EF-Net',
        'tsmmf_v2': 'TSMMF', 'tsfnet_v2': 'TSFNet', 'efdfnet_v2': 'EFDFNet', 'eca_fusion_v2': 'ECA-Fusion',
        'dbstfn_v2': 'DBSTFN', 'asac_net': 'ASAC-Net', 'tafn': 'TAFN', 'efmlnet': 'EFMLNet', 'he_m2nn': 'HE-M2NN'}

TASK_ORDER = ['MA', 'HEFMI_P', 'HEFMI_N', 'MI', 'WG', 'DSR', 'NBACK',
              'DS7_FULL', 'DS7_NBACK', 'DS7_NBMA', 'DS7V2_FULL', 'DS7V2_NBACK', 'DS7V2_NBMA']
tasks = [t for t in TASK_ORDER if any(r['task'] == t for r in ROWS)]

models = sorted({r['model'] for r in ROWS},
                key=lambda m: -np.mean([float(r['delta']) for r in ROWS if r['model'] == m]))
cell = {(r['model'], r['task']): r for r in ROWS}

norm = TwoSlopeNorm(vmin=-15, vcenter=0, vmax=15)
cmap = plt.cm.RdBu  # red = negative (fusion worse), blue = positive

fig, ax = plt.subplots(figsize=(9.8, 6.6))
for i, m in enumerate(models):
    for j, t in enumerate(tasks):
        r = cell.get((m, t))
        y = len(models) - 1 - i
        if r is None:
            ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor='#f2f2f2',
                                       edgecolor='white', lw=1.2, hatch='///'))
            continue
        d = float(r['delta'])
        lo = float(r['lo'])
        hi = float(r['hi'])
        sig = (lo > 0) or (hi < 0)
        ax.add_patch(plt.Rectangle((j, y), 1, 1,
                                   facecolor=cmap(norm(d)), edgecolor='white', lw=1.2))
        ax.text(j + 0.5, y + 0.44, f'{d:+.0f}', ha='center', va='center',
                fontsize=6.4, fontweight='bold' if sig else 'normal',
                color='white' if abs(d) > 8 else '#222222')
        if sig:
            ax.plot(j + 0.85, y + 0.82, marker='o', ms=2.0, color='#111111', zorder=5)

ax.set_xlim(0, len(tasks))
ax.set_ylim(0, len(models))
ax.set_xticks([j + 0.5 for j in range(len(tasks))])
ax.set_xticklabels(tasks, fontsize=7.2, rotation=30, ha='left')
ax.set_yticks([len(models) - 1 - i + 0.5 for i in range(len(models))])
ax.set_yticklabels([DISP.get(m, m) for m in models], fontsize=7.4)
ax.xaxis.set_ticks_position('top')
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.015, aspect=30)
cb.set_label('fusion $-$ own EEG arm (pp)', fontsize=8)
cb.ax.tick_params(labelsize=7)

legend = [mpatches.Patch(facecolor='#f2f2f2', hatch='///', edgecolor='#bbbbbb', label='not observed'),
          plt.Line2D([], [], marker='o', color='w', mfc='#111111', ms=4, label='95% bootstrap CI excl. zero')]
ax.legend(handles=legend, loc='upper left', bbox_to_anchor=(0, -0.03), fontsize=7, frameon=False, ncol=2)
ax.set_title('Fusion minus own-architecture EEG arm (pp), frozen ledger, 149 paired strata (clock-solvable views excluded)',
             fontsize=9, pad=30)
fig.tight_layout()
for suf in ('pdf', 'svg', 'png'):
    fig.savefig(rf'/mnt/d/EEG-fNIRS/figures/fig23_fusion_vs_eegarm.{suf}', dpi=300, bbox_inches='tight')
print('OK fig23 matrix, models:', len(models), 'tasks:', len(tasks), 'cells:', len(ROWS))
