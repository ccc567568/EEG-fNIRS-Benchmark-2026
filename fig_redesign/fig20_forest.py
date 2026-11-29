"""fig20 REDESIGNED: dual-reference significance matrix from the frozen ledger.

Input: analysis/frozen_dual_reference.csv (670 rows = candidate x task x
protocol x reference, participant-paired deltas with bootstrap CIs).

Design: two panels (fusion - EEG reference / fusion - fNIRS reference),
rows = tasks grouped by dataset family, columns = all 19 fusion candidates.
Cell colour = signed paired delta macro-F1 (pp), capped at +/-30;
a black dot marks cells whose 95% CI excludes zero; grey = not populated.
P3 panel is primary (strictest protocol); the figure makes the headline
visible at a glance: no cell is positive-significant in both panels.
"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path('/mnt/d/EEG-fNIRS')
rows = list(csv.DictReader(open(ROOT / 'analysis' / 'frozen_dual_reference.csv', encoding='utf-8')))

MODELS = ['early_concat', 'late_vote', 'attn_fusion', 'cross_attn_v2',
          'sta_net_v2', 'dygfn_v2', 'mstfdn_v2', 'caal_v2', 'deepsync_v2', 'efnet_v2',
          'tsmmf_v2', 'tsfnet_v2', 'efdfnet_v2', 'eca_fusion_v2', 'dbstfn_v2', 'asac_net',
          'tafn', 'efmlnet', 'he_m2nn']
DISP = {'early_concat': 'EarlyConcat', 'late_vote': 'LateVote', 'attn_fusion': 'AttnFusion',
        'cross_attn_v2': 'CrossAttn-v2', 'sta_net_v2': 'STA-Net', 'dygfn_v2': 'DyGFN',
        'mstfdn_v2': 'MSTFDN', 'caal_v2': 'CAAL', 'deepsync_v2': 'DeepSyncNet', 'efnet_v2': 'EF-Net',
        'tsmmf_v2': 'TSMMF', 'tsfnet_v2': 'TSFNet', 'efdfnet_v2': 'EFDFNet', 'eca_fusion_v2': 'ECA-Fusion',
        'dbstfn_v2': 'DBSTFN', 'asac_net': 'ASAC-Net', 'tafn': 'TAFN', 'efmlnet': 'EFMLNet', 'he_m2nn': 'HE-M2NN'}

PROTO = 'P3'

# collect: data[reference][(task, model)] = (delta, lo, hi)
data = {'eegnet_v2': {}, 'fnirs_conv': {}}
tasks_seen = []
for r in rows:
    if r['protocol'] != PROTO:
        continue
    if r['candidate'] not in MODELS:
        continue
    key = (r['task'], r['candidate'])
    try:
        data[r['reference']][key] = (float(r['delta_f1_pp']), float(r['ci_lo']), float(r['ci_hi']))
    except (ValueError, TypeError):
        continue
    if r['task'] not in tasks_seen:
        tasks_seen.append(r['task'])


def fam(task):
    if task.startswith('DS7V2'):
        return 3
    if task.startswith('DS7'):
        return 2
    if task.startswith('HEFMI'):
        return 1
    return 0


tasks = sorted(tasks_seen, key=lambda t: (fam(t), t))
print('tasks:', tasks)

# keep only models with at least one populated cell
models = [m for m in MODELS if any((t, m) in data['eegnet_v2'] or (t, m) in data['fnirs_conv'] for t in tasks)]
print('models populated:', len(models))

CAP = 30.0
cmap = plt.get_cmap('RdYlGn')

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
titles = {'eegnet_v2': '(a) fusion $-$ EEG reference (P3)', 'fnirs_conv': '(b) fusion $-$ fNIRS reference (P3)'}
for ax, ref in zip(axes, ['eegnet_v2', 'fnirs_conv']):
    mat = np.full((len(tasks), len(models)), np.nan)
    sig = np.zeros((len(tasks), len(models)), dtype=bool)
    for i, t in enumerate(tasks):
        for j, m in enumerate(models):
            v = data[ref].get((t, m))
            if v is None:
                continue
            d, lo, hi = v
            mat[i, j] = max(-CAP, min(CAP, d))
            sig[i, j] = (lo > 0) or (hi < 0)
    # draw cells manually for crisp control
    for i in range(len(tasks)):
        for j in range(len(models)):
            if np.isnan(mat[i, j]):
                ax.add_patch(plt.Rectangle((j, len(tasks) - 1 - i), 1, 1, facecolor='#eeeeee', edgecolor='white', lw=0.6))
            else:
                v = mat[i, j]
                x = (v + CAP) / (2 * CAP)
                ax.add_patch(plt.Rectangle((j, len(tasks) - 1 - i), 1, 1, facecolor=cmap(x), edgecolor='white', lw=0.6))
                if sig[i, j]:
                    ax.plot(j + 0.82, len(tasks) - 1 - i + 0.82, marker='o', ms=2.4, color='black', zorder=5)
                ax.text(j + 0.5, len(tasks) - 1 - i + 0.42, f'{v:+.0f}', ha='center', va='center',
                        fontsize=4.6, color='black', zorder=4)
    ax.set_xlim(0, len(models))
    ax.set_ylim(0, len(tasks))
    ax.set_xticks(np.arange(len(models)) + 0.5)
    ax.set_xticklabels([DISP[m] for m in models], rotation=38, ha='left', fontsize=6.2)
    ax.xaxis.set_ticks_position('top')
    ax.set_yticks(np.arange(len(tasks)) + 0.5)
    if ref == 'eegnet_v2':
        ax.set_yticklabels(tasks[::-1], fontsize=6.4)
    else:
        ax.set_yticklabels([])
    ax.set_title(titles[ref], fontsize=8.5, loc='left')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

# colorbar on a dedicated axis at the far right (no overlap with panels)
import matplotlib.cm as cm
sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-CAP, CAP))
sm.set_array([])
fig.subplots_adjust(right=0.90)
cax = fig.add_axes((0.925, 0.18, 0.014, 0.62))
cbar = fig.colorbar(sm, cax=cax)
cbar.set_label('paired delta macro-F1 (pp), capped at $\\pm$30', fontsize=7)
cbar.ax.tick_params(labelsize=6.5)

fig.text(0.5, 0.012,
         'black dot = 95% bootstrap CI excludes zero; grey = stratum not populated on the frozen ledger. '
         'No cell is positive-significant in both panels.',
         ha='center', fontsize=7, color='#333333')
for suf in ('pdf', 'svg', 'png'):
    fig.savefig(ROOT / 'figures' / f'fig20_forest.{suf}', dpi=300, facecolor='white', bbox_inches='tight')
plt.close(fig)

# verification printout: dual-positive census
dual_pos = 0
tested = 0
for i, t in enumerate(tasks):
    for j, m in enumerate(models):
        a = data['eegnet_v2'].get((t, m))
        b = data['fnirs_conv'].get((t, m))
        if a and b:
            tested += 1
            if a[1] > 0 and b[1] > 0:
                dual_pos += 1
print(f'P3 dual-complete model x task cells: {tested}; positive-CI on BOTH references: {dual_pos}')
print('saved figures/fig20_forest.{pdf,svg,png}')
