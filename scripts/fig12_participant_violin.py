"""fig12: participant-level fusion-gain distributions (RQ3 evidence).

Source: analysis/participant_effects.csv -- one row per
(task, protocol, candidate, reference, participant), where delta_pp is the
paired fusion-minus-reference macro-F1 difference in percentage points
(seeds/folds averaged within participant upstream by analyze_snapshot.py).

Layout: two side-by-side panels, delta vs eegnet_v2 (left) and vs fnirs_conv
(right). Within each panel, every (task, protocol) group with >=8 participants
gets four violins, one per baseline candidate, with per-participant scatter
and a mean tick overlaid. Style follows render_figures.py conventions.
"""
import csv
import json
import sys
from pathlib import Path

try:
    import matplotlib
except ImportError:  # local Windows fallback: uv-cached matplotlib build
    sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
    import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from model_names import disp
CSV_PATH = ROOT / 'analysis' / 'participant_effects.csv'
OUT_DIR = ROOT / 'figures'
STEM = 'fig12_participant_violin'

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'text.usetex': False, 'font.size': 9,
                     'axes.labelsize': 9, 'axes.titlesize': 10, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': .8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                     'axes.unicode_minus': False, 'savefig.facecolor': 'white'})

# Repo palette (render_figures.py): light blue, orange, green, dark navy, grey.
CANDIDATES = ['early_concat', 'late_vote', 'attn_fusion', 'cross_attn_v2']
CAND_STYLE = {'early_concat': ('#A8C8E8', disp('early_concat')),
              'late_vote': ('#D55E00', disp('late_vote')),
              'attn_fusion': ('#3A8B3A', disp('attn_fusion')),
              'cross_attn_v2': ('#1B3D6E', disp('cross_attn_v2'))}
GREY = '#777777'
MIN_PARTICIPANTS = 8          # (task, protocol) group eligibility
MIN_VIOLIN_N = 5              # below this, draw points+mean only (KDE meaningless)
TASK_ORDER = {'MA': 0, 'MI': 1, 'HEFMI_P': 2, 'HEFMI_N': 3}
PROTO_ORDER = {'P2': 0, 'P3': 1}
PANELS = [('eegnet_v2', 'a  Relative to EEGNet'),
          ('fnirs_conv', 'b  Relative to fNIRS-CNN')]
GROUP_GAP = 1.08              # x spacing between (task, protocol) groups
VIOLIN_STEP = 0.205           # centre-to-centre spacing of the four candidates
VIOLIN_W = 0.18
JITTER = 0.045

rows = list(csv.DictReader(CSV_PATH.open(encoding='utf-8')))
for r in rows:
    r['delta_pp'] = float(r['delta_pp'])

# values[(reference, task, protocol, candidate)] -> np.array of participant deltas
values = {}
group_parts = {}              # (reference, task, protocol) -> set of participants
for r in rows:
    key = (r['reference'], r['task'], r['protocol'], r['candidate'])
    values.setdefault(key, []).append(r['delta_pp'])
    group_parts.setdefault(key[:3], set()).add(r['participant'])
values = {k: np.asarray(v) for k, v in values.items()}

# Eligible groups: >=MIN_PARTICIPANTS unique participants under either
# reference; dedupe on (task, protocol) so both panels share identical x
# positions, ordered by task then protocol.
eligible = {(task, proto) for (_ref, task, proto), parts in group_parts.items()
            if len(parts) >= MIN_PARTICIPANTS}
groups = sorted(eligible,
                key=lambda tp: (TASK_ORDER.get(tp[0], 9), PROTO_ORDER.get(tp[1], 9), tp[0], tp[1]))

all_vals = np.concatenate(list(values.values()))
y_lo, y_hi = all_vals.min(), all_vals.max()
pad = max(4.0, 0.08 * (y_hi - y_lo))
y_lim = (y_lo - pad, y_hi + pad)

rng = np.random.default_rng(20261210)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)

skipped_violins = []
for ax, (ref, title) in zip(axes, PANELS):
    for gi, (task, proto) in enumerate(groups):
        x0 = gi * GROUP_GAP
        for ci, cand in enumerate(CANDIDATES):
            vals = values.get((ref, task, proto, cand))
            if vals is None or len(vals) == 0:
                continue
            x = x0 + (ci - 1.5) * VIOLIN_STEP
            color, _label = CAND_STYLE[cand]
            if len(vals) >= MIN_VIOLIN_N:
                vp = ax.violinplot(vals, positions=[x], widths=VIOLIN_W,
                                   showmeans=False, showmedians=False, showextrema=False)
                for body in vp['bodies']:
                    body.set_facecolor(color)
                    body.set_edgecolor(color)
                    body.set_alpha(0.55)
                    body.set_linewidth(0.6)
                    body.set_zorder(2)
            else:
                skipped_violins.append((ref, task, proto, cand, len(vals)))
                ax.text(x, vals.min(), f'n={len(vals)}', ha='center', va='top',
                        fontsize=5.5, color=GREY)
            ax.scatter(x + rng.uniform(-JITTER, JITTER, len(vals)), vals,
                       s=5.5, color=color, alpha=0.4, linewidths=0, zorder=3)
            ax.hlines(vals.mean(), x - VIOLIN_W / 2, x + VIOLIN_W / 2,
                      color='black', lw=1.1, zorder=4)
    ax.axhline(0, color=GREY, ls='--', lw=.8, zorder=1)
    for gi in range(1, len(groups)):
        ax.axvline(gi * GROUP_GAP - GROUP_GAP / 2, color='#E3E3E3', lw=.5, zorder=0)
    ax.set_xticks([gi * GROUP_GAP for gi in range(len(groups))])
    ax.set_xticklabels([f'{task}/{proto}' for task, proto in groups],
                       rotation=35, ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.5 * GROUP_GAP, (len(groups) - 0.5) * GROUP_GAP)
    ax.set_ylim(y_lim)
    ax.set_title(title, loc='left', fontweight='bold')
    for side, sp in ax.spines.items():
        sp.set_visible(side in ('left', 'bottom'))
    ax.tick_params(direction='out', length=3, width=.8)
    ax.grid(False)
    # participant count under each group, inside the axes near the bottom
    for gi, (task, proto) in enumerate(groups):
        n = len(group_parts.get((ref, task, proto), set()))
        ax.text(gi * GROUP_GAP, 0.015, f'n={n}', transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=6.3, color=GREY)

axes[0].set_ylabel('Fusion - reference (macro-F1, pp)')

handles = [Patch(facecolor=CAND_STYLE[c][0], edgecolor=CAND_STYLE[c][0],
                 alpha=0.6, label=CAND_STYLE[c][1]) for c in CANDIDATES]
fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False,
           handlelength=1.2, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
fig.subplots_adjust(left=0.075, right=0.995, bottom=0.10, top=0.87, wspace=0.08)

OUT_DIR.mkdir(parents=True, exist_ok=True)
written = []
for suffix in ['pdf', 'svg', 'png']:
    path = OUT_DIR / f'{STEM}.{suffix}'
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    written.append(str(path))
plt.close(fig)

print(json.dumps({'written': written, 'groups': [f'{t}/{p}' for t, p in groups],
                  'skipped_violins_lt5': skipped_violins, 'ylim': list(y_lim)},
                 ensure_ascii=False, indent=1))
