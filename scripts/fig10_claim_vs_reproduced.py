"""fig10 REGENERATED from the frozen ledger with TASK-MATCHED reproduction.

Change vs the legacy version: reproduction values are no longer pooled over
our whole task grid. Each claim is reproduced only on the tasks the paper
itself used (survey coding, tab:survey), computed from
data/frozen_final/frozen_admitted.jsonl.gz --- the sole evidence base.

Dataset mapping (survey -> our tasks):
  Shin'17 (A)      -> {MA, MI}        (datasetA)
  Shin'18 (B / WG) -> {WG}            (datasetB)
  Shin'17/'18      -> {MA, MI, WG}
  Shin'17 MI       -> {MI}
  self-collected / own data (TAFN, ASAC-Net, TSMMF) -> no task correspondence;
  these are annotated as non-comparable and reproduced pooled over our grid.
"""
import sys
import csv
import gzip
import json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
sys.path.insert(0, str(ROOT / "scripts"))
from model_names import disp
FROZEN = ROOT / "data" / "frozen_final" / "frozen_admitted.jsonl.gz"
OUT = ROOT / "figures"

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
 'mathtext.fontset': 'stix', 'text.usetex': False, 'font.size': 9,
 'axes.labelsize': 9, 'axes.titlesize': 10, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
 'legend.fontsize': 8, 'axes.linewidth': .8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
 'svg.fonttype': 'none', 'axes.unicode_minus': False, 'savefig.facecolor': 'white'})

C = {'P1': '#1B3D6E', 'P1t': '#2E7D6B', 'P2': '#C9752E', 'P3': '#8A62C2'}
RED = '#C0352B'
GREY = '#777777'

PROTO_TIER = {
    'window_random_leakage': 'P1', 'window_random_leakage_aware': 'P1',
    'P1_trial': 'P1t', 'P1_trial_aware': 'P1t',
    'P2_session': 'P2', 'P2_session_aware': 'P2',
    'P3_loso': 'P3', 'P3_loso_aware': 'P3',
}

# ---------------- aggregate frozen ledger: rows-weighted mean macro-F1 per (teacher, tier, task) ---
acc = defaultdict(lambda: [0.0, 0])   # (teacher, tier, task) -> [sum, n]
with gzip.open(FROZEN, 'rt', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r.get('eeg_only'):
            continue
        tier = PROTO_TIER.get(r.get('protocol'))
        if tier is None:
            continue
        v = r.get('test_macro_f1')
        if v is None or not np.isfinite(v):
            continue
        k = (r['teacher'], tier, r['task'])
        acc[k][0] += float(v)
        acc[k][1] += 1


def repro_taskmatched(model, tier, tasks):
    """rows-weighted mean over the given task set at the protocol tier."""
    s = 0.0
    n = 0
    for t in tasks:
        key = (model, tier, t)
        if key in acc:
            s += acc[key][0]
            n += acc[key][1]
    if n == 0:
        return None, 0
    return 100.0 * s / n, n


# (model, claim %, claimed tier, repro tier, kind, task-set)
SHIN1718 = {'MA', 'MI', 'WG'}
SHIN17A = {'MA', 'MI'}
SHIN18 = {'WG'}
SHIN17MI = {'MI'}
POOLED = None   # no task correspondence possible

CLAIMS = [
    ('sta_net_v2',     77.9, 'P2',  'P2',  'acc',      SHIN1718),
    ('tsfnet_v2',      79.2, 'P2',  'P2',  'acc',      SHIN1718),
    ('efmlnet',        71.5, 'P3',  'P3',  'acc',      SHIN17MI),
    ('he_m2nn',        82.1, 'P1t', 'P1t', 'acc',      SHIN17A),
    ('tafn',           98.0, 'P1t', 'P1t', 'mismatch', POOLED),
    ('mstfdn_v2',      97.0, 'P1t', 'P1t', 'acc',      SHIN1718),
    ('caal_v2',        81.5, 'P1t', 'P1t', 'acc',      SHIN1718),
    ('caal_v2',        75.8, 'P3',  'P3',  'acc',      SHIN1718),
    ('asac_net',       80.5, 'P3',  'P3',  'nc',       POOLED),
    ('deepsync_v2',    98.9, 'P1',  'P1',  'acc',      SHIN18),
    ('efnet_v2',       99.4, 'P1',  'P1',  'f1',       SHIN18),
    ('efnet_v2',       65.1, 'P3',  'P3',  'acc',      SHIN18),
    ('eca_fusion_v2',  83.3, 'P1',  'P1',  'acc',      SHIN17MI),
    ('eca_fusion_v2',  71.5, 'P3',  'P3',  'acc',      SHIN17MI),
    ('efdfnet_v2',     84.6, 'P1t', 'P1t', 'acc',      SHIN1718),
    ('efdfnet_v2',     72.4, 'P3',  'P3',  'acc',      SHIN1718),
    ('dbstfn_v2',      83.5, 'P1',  'P1',  'acc',      SHIN1718),
    ('tsmmf_v2',       76.2, 'P3',  'P3',  'nc',       POOLED),
]
PAIRS = ['caal_v2', 'efnet_v2', 'eca_fusion_v2', 'efdfnet_v2']

# ---------------- compute points ----------------
pts = []
print(f"{'model':15s} {'tier':4s} {'claim%':>7s} {'repro%':>7s} {'gap':>7s} {'rows':>6s}  tasks")
for m, claim, tier, proto, kind, tset in CLAIMS:
    if tset is None:
        # pooled fallback for self-collected-data papers
        s = 0.0
        n = 0
        for (tt, pr, _t), (ss, nn) in acc.items():
            if tt == m and pr == proto:
                s += ss
                n += nn
        if n == 0:
            print(f'WARNING: no rows for {m} @ {proto} -- skipped')
            continue
        y = 100.0 * s / n
        tlabel = 'pooled(no task match)'
    else:
        y, n = repro_taskmatched(m, proto, tset)
        tlabel = '+'.join(sorted(tset))
        if y is None:
            print(f'WARNING: no task-matched rows for {m} @ {proto} -- skipped')
            continue
    pts.append((m, claim, tier, proto, kind, claim, y))
    print(f'{m:15s} {tier:4s} {claim:7.1f} {y:7.2f} {claim - y:7.2f} {n:6d}  {tlabel}')

# ---------------- figure (layout identical to legacy version) ----------------
fig = plt.figure(figsize=(9.6, 4.9))
ax = fig.add_axes((0.065, 0.13, 0.40, 0.74))
ax2 = fig.add_axes((0.575, 0.13, 0.405, 0.74))

ax.set_xlim(40, 105)
ax.set_ylim(40, 105)
ax.set_xlabel('claimed metric in paper, own protocol (%)')
ax.set_ylabel("reproduced mean macro-F1 (%)\nsame tier, paper's tasks")
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.tick_params(direction='out', length=3, width=.8)
ax.set_xticks(range(40, 106, 10))
ax.set_yticks(range(40, 106, 10))

ax.plot([40, 105], [40, 105], ls='-', lw=.9, color='#444444', zorder=1)
ax.text(103, 104.2, '$y=x$', fontsize=8, color='#444444', ha='right')

for m in PAIRS:
    q = [p for p in pts if p[0] == m]
    if len(q) == 2:
        ax.plot([q[0][5], q[1][5]], [q[0][6], q[1][6]], color='#AAAAAA', lw=.8, zorder=2)

LAB = {
    ('sta_net_v2', 77.9): (-9, -1, 'right', None), ('tsfnet_v2', 79.2): (0, 11, 'center', None),
    ('efmlnet', 71.5): (0, 9, 'center', None), ('he_m2nn', 82.1): (8, 0, 'left', None),
    ('tafn', 98.0): (7, 0, 'left', None), ('mstfdn_v2', 97.0): (7, -1, 'left', None),
    ('caal_v2', 81.5): (-7, 2, 'right', None), ('caal_v2', 75.8): (-8, 15, 'right', 3),
    ('asac_net', 80.5): (58, -13, 'center', 20), ('deepsync_v2', 98.9): (-8, -2, 'right', None),
    ('efnet_v2', 99.4): (0, -15, 'center', None), ('efnet_v2', 65.1): (-8, 2, 'right', None),
    ('eca_fusion_v2', 83.3): (9, 3, 'left', None), ('eca_fusion_v2', 71.5): (-42, -13, 'center', 32),
    ('efdfnet_v2', 84.6): (8, 0, 'left', None), ('efdfnet_v2', 72.4): (0, -13, 'center', None),
    ('dbstfn_v2', 83.5): (6, -10, 'left', None), ('tsmmf_v2', 76.2): (47, -13, 'center', 17),
}
for m, name, tier, proto, kind, x, y in pts:
    if kind == 'mismatch':
        ax.plot(x, y, marker='o', ms=5.6, mfc='white', mec=RED, mew=1.1, zorder=4)
    elif kind == 'nc':
        ax.plot(x, y, marker='s', ms=5.2, mfc='white', mec=C[tier], mew=1.1, zorder=4)
    elif kind == 'f1':
        ax.plot(x, y, marker='^', ms=6.0, mfc=C[tier], mec='black', mew=.6, zorder=4)
    else:
        ax.plot(x, y, marker='o', ms=5.2, mfc=C[tier], mec='black', mew=.6, zorder=4)
    dx, dy, ha, lead = LAB.get((m, x), (0, 7, 'center', None))
    kw = {}
    if lead:
        kw['arrowprops'] = dict(arrowstyle='-', color='#9A9A9A', lw=.45, shrinkA=lead, shrinkB=3.5)
    ax.annotate(disp(m), (x, y), textcoords='offset points', xytext=(dx, dy), fontsize=6.3,
                color='#222222', ha=ha, va='center', zorder=5, **kw)

ax.text(42.0, 86.0, 'reproduced = frozen-ledger mean macro-F1, same tier,\n'
        'task-matched to each paper; squares = no task correspondence\n'
        '(self-collected data), pooled over our grid for reference only',
        fontsize=6.0, color=GREY, va='bottom')
ax.set_title('(a)', fontsize=8.5, loc='left', pad=2, fontweight='bold')

rows = []
for m, name, tier, proto, kind, x, y in pts:
    rows.append((m, tier, kind, x - y, x))
rows.sort(key=lambda r: r[3])
ylab = [f"{disp(r[0])} ({r[1]})" for r in rows]
yy = np.arange(len(rows))
ax2.axvline(0, color='#333333', lw=.9, zorder=1)
for (m, tier, kind, gap, _x), yv in zip(rows, yy):
    col = RED if kind == 'mismatch' else C[tier]
    ls = ':' if kind == 'nc' else '-'
    ax2.plot([0, gap], [yv, yv], color=col, lw=1.6, alpha=.75, zorder=2, ls=ls)
    mk = '^' if kind == 'f1' else ('s' if kind == 'nc' else 'o')
    mfc = 'white' if kind in ('mismatch', 'nc') else col
    ax2.plot(gap, yv, marker=mk, ms=5.4, mfc=mfc, mec=col if kind in ('mismatch', 'nc') else 'black',
             mew=1.1 if kind in ('mismatch', 'nc') else .6, zorder=3)
    ax2.text(gap + (0.9 if gap >= 0 else -0.9), yv, f'{gap:+.1f}', va='center',
             ha='left' if gap >= 0 else 'right', fontsize=5.6, color='#333333')
ax2.set_yticks(yy)
ax2.set_yticklabels(ylab, fontsize=6.4)
ax2.set_xlabel('claim $-$ reproduced (macro-F1 pp)')
ax2.set_xlim(min(-8, min(r[3] for r in rows) * 1.15), max(r[3] for r in rows) * 1.15 + 6)
for s in ('top', 'right'):
    ax2.spines[s].set_visible(False)
ax2.tick_params(direction='out', length=3, width=.8)
ax2.grid(axis='x', ls=':', lw=.4, color='#cccccc')
ax2.set_axisbelow(True)
ax2.set_title('(b)', fontsize=8.5, loc='left', pad=2, fontweight='bold')

leg = [Line2D([], [], marker='o', color='w', mfc=C[t], mec='black', ms=5.2, label=t)
       for t in ('P1', 'P1t', 'P2', 'P3')]
leg += [Line2D([], [], color='#AAAAAA', lw=.8, label='same model, 2nd claim'),
        Line2D([], [], marker='^', color='w', mfc='#888888', mec='black', ms=5.6,
               label='claim is F1 (not acc.)'),
        Line2D([], [], marker='o', color='w', mfc='white', mec=RED, ms=5.6, mew=1.1,
               label='claim/protocol mismatch'),
        Line2D([], [], marker='s', color='w', mfc='white', mec='#888888', ms=5.6, mew=1.1,
               label='no task correspondence')]
fig.legend(handles=leg, loc='upper center', ncol=4, frameon=False, fontsize=6.6,
           handletextpad=.4, columnspacing=1.0, bbox_to_anchor=(0.52, 1.0))

for suf in ('pdf', 'svg', 'png'):
    fig.savefig(OUT / f'fig10_claim_vs_reproduced.{suf}', dpi=300, facecolor='white', bbox_inches='tight')
plt.close(fig)
print('saved figures/fig10_claim_vs_reproduced.{pdf,svg,png}')
