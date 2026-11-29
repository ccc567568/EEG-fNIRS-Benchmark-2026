"""EEG-Arena Fig.2-style model x task performance heatmap.

Two side-by-side panels sharing one row order: left = P2 (session-held-out),
right = P3 (LOSO).  Rows = models, ordered by coverage family first (models
with complete P2 task coverage on top, partial coverage below) and by P2
global rows-weighted mean macro-F1 descending within each family; the same
key is used by fig14 so the two figures are directly comparable row-by-row.
A purple navigation strip on the left marks the coverage bands
(full vs. partial).  Columns = tasks grouped by dataset family; a whole
dataset block is dropped from a panel only when it was never observed under
that protocol (P2 has no DS7v2 runs).  Cells are annotated with white text
on dark fills and dark text on light fills; missing cells are flat light
grey with no symbol (grey = not applicable / not observed).

Data: analysis/stratum_inventory.csv filtered to modality=='multimodal',
protocol in {P2, P3}.
"""
import sys
sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import csv as _csv
from collections import defaultdict as _dd
from pathlib import Path
from matplotlib.colors import TwoSlopeNorm, ListedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from model_names import disp
CSV = ROOT / 'analysis' / 'stratum_inventory.csv'
OUT = ROOT / 'figures'

GREY = '#e6e6e6'                       # missing cells (both heatmap figures)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,
 'legend.fontsize':8,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})

# ---------------------------------------------------------------- data
# stdlib-only replacement for the pandas read/groupby (pandas not installed
# on the render host)
_rows = list(_csv.DictReader(open(CSV, encoding='utf-8')))
sub = [r for r in _rows if r['modality'] == 'multimodal'
       and r['protocol'] in ('P2', 'P3')
       and r['mean_macro_f1'] not in ('', 'None') and r['rows'] not in ('', 'None')]

_acc = _dd(lambda: [0.0, 0.0])          # (model,task,proto) -> [wf, w]
for r in sub:
    w = float(r['rows']); f = float(r['mean_macro_f1'])
    _acc[(r['model'], r['task'], r['protocol'])][0] += w * f
    _acc[(r['model'], r['task'], r['protocol'])][1] += w
AGG = {k: s / w for k, (s, w) in _acc.items() if w}

# task columns: dataset-grouped order
TASK_GROUPS = [
    ('A',     ['MA', 'MI']),
    ('B',     ['WG', 'NBACK', 'DSR']),
    ('HEFMI', ['HEFMI_N', 'HEFMI_P']),
    ('DS7',   ['DS7_FULL', 'DS7_NBACK', 'DS7_NBMA']),
    ('DS7v2', ['DS7V2_FULL', 'DS7V2_NBACK', 'DS7V2_NBMA']),
]
present = {p: {k[1] for k in AGG if k[2] == p} for p in ('P2', 'P3')}
union = present['P2'] | present['P3']

def panel_groups(proto):
    """Groups for one panel. A task survives if observed under either
    protocol (keeps shared columns aligned across panels); a whole dataset
    block is dropped only when nothing in it was observed under `proto`
    (e.g. DS7v2 under P2)."""
    out = []
    for label, tasks in TASK_GROUPS:
        kept = [t for t in tasks if t in union]
        if kept and any(t in present[proto] for t in tasks):
            out.append((label, kept))
    return out

PGROUPS = {p: panel_groups(p) for p in ('P2', 'P3')}
PTASKS  = {p: [t for _, ts in PGROUPS[p] for t in ts] for p in ('P2', 'P3')}

# short column labels (dataset prefix is carried by the group header)
SHORT = {'MA': 'MA', 'MI': 'MI', 'WG': 'WG', 'NBACK': 'N-back', 'DSR': 'DSR',
         'HEFMI_N': 'N', 'HEFMI_P': 'P',
         'DS7_FULL': 'full', 'DS7_NBACK': 'n-back', 'DS7_NBMA': 'nb-ma',
         'DS7V2_FULL': 'full', 'DS7V2_NBACK': 'n-back', 'DS7V2_NBMA': 'nb-ma'}

# ---------------------------------------------------------------- row order
# Shared with fig14: coverage family first (number of unobserved P2 task
# columns ascending -> missing cells cluster into the bottom-right staircase),
# then P2 global rows-weighted mean desc (fallback P3).
filled_p2 = {(k[0], k[1]) for k in AGG if k[2] == 'P2'}
P2T = PTASKS['P2']

def gmean(model, proto):
    a = [v for (m_, _t, p_), v in _acc.items() if m_ == model and p_ == proto]
    return sum(v[0] for v in a) / sum(v[1] for v in a) if a else -np.inf

def n_miss_p2(model):
    return sum(1 for t in P2T if (model, t) not in filled_p2)

def row_key(model):
    return (n_miss_p2(model), -gmean(model, 'P2'), -gmean(model, 'P3'), model)

MODELS = sorted({k[0] for k in AGG}, key=row_key)
NROW = len(MODELS)
ROWLBL = [disp(m) for m in MODELS]
BAND = [0 if n_miss_p2(m) == 0 else 1 for m in MODELS]   # 0=full, 1=partial
BAND_LBL = {0: 'complete', 1: 'partial'}

def matrix(proto):
    return np.array([[AGG.get((m, t, proto), np.nan) for t in PTASKS[proto]]
                     for m in MODELS], dtype=float)

M = {p: matrix(p) for p in ('P2', 'P3')}

# ---------------------------------------------------------------- plot
norm = TwoSlopeNorm(vmin=0.30, vcenter=0.50, vmax=0.90)
cmap = plt.get_cmap('RdYlGn').copy()
cmap.set_bad(GREY)
band_cmap = ListedColormap(['#5b4a8a', '#b3a4d4'])

fig = plt.figure(figsize=(7.3, 6.6))
gs = fig.add_gridspec(1, 4, width_ratios=[0.42, len(PTASKS['P2']),
                                         len(PTASKS['P3']), 0.45],
                      left=0.105, right=0.905, top=0.905, bottom=0.10,
                      wspace=0.05)
axb  = fig.add_subplot(gs[0])                     # row-group strip
axP2 = fig.add_subplot(gs[1], sharey=axb)
axP3 = fig.add_subplot(gs[2], sharey=axb)
axc  = fig.add_subplot(gs[3])                     # colorbar axis

# row-group navigation strip (MSTFDN-style vertical band labels)
axb.imshow(np.asarray(BAND).reshape(-1, 1), cmap=band_cmap, vmin=0, vmax=1,
           aspect='auto', interpolation='nearest')
axb.set_xlim(-0.5, 0.5)
axb.set_xticks([])
axb.set_yticks(range(NROW))
axb.set_yticklabels(ROWLBL, fontsize=6.4)
axb.tick_params(which='both', length=0, pad=2)
axb.set_ylabel('model', fontsize=8)
for s in axb.spines.values():
    s.set_visible(False)
bpos = {}
for i, b in enumerate(BAND):
    bpos.setdefault(b, [i, i])
    bpos[b][1] = i
for b, (i0, i1) in sorted(bpos.items()):
    axb.text(0, (i0 + i1) / 2.0, BAND_LBL[b], rotation=90, ha='center',
             va='center', fontsize=5.3, color='white')
# band separators: heavier rule across strip + both panels
band_edges = [i - 0.5 for i in range(1, NROW) if BAND[i] != BAND[i - 1]]
for y in band_edges:
    for a in (axb, axP2, axP3):
        a.axhline(y, color='#444444', lw=1.1)

im = None
for ax, proto, title in zip((axP2, axP3), ('P2', 'P3'),
                            ('P2  session-held-out', 'P3  LOSO')):
    Z = np.ma.masked_invalid(M[proto])
    tasks_p = PTASKS[proto]
    ncol = len(tasks_p)
    im = ax.imshow(Z, cmap=cmap, norm=norm, aspect='auto',
                   interpolation='nearest')
    # cell annotations: white on dark fill, dark on light fill; missing = bare grey
    for i in range(NROW):
        for j in range(ncol):
            v = M[proto][i, j]
            if np.isfinite(v):
                r, g_, b_, _ = cmap(norm(v))
                lum = 0.299 * r + 0.587 * g_ + 0.114 * b_
                ax.text(j, i, f'{v * 100:.1f}', ha='center', va='center',
                        fontsize=5.4, color='white' if lum < 0.45 else '#1a1a1a')
    # white cell grid + thicker dataset-group separators
    ax.set_xticks(np.arange(-.5, ncol, 1), minor=True)
    ax.set_yticks(np.arange(-.5, NROW, 1), minor=True)
    ax.grid(which='minor', color='white', lw=0.6)
    bounds = np.cumsum([len(ts) for _, ts in PGROUPS[proto]])[:-1] - 0.5
    for bb in bounds:
        ax.axvline(bb, color='white', lw=2.2)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.tick_params(which='major', length=0, pad=2)
    ax.set_xticks(range(ncol))
    ax.set_xticklabels([SHORT.get(t, t) for t in tasks_p], rotation=90,
                       fontsize=6)
    ax.set_title(title, fontsize=9.5, pad=15)
    # dataset-group header in the strip just above the heatmap
    pos = 0
    for g, ts in PGROUPS[proto]:
        ax.text(pos + (len(ts) - 1) / 2.0, -0.85, g, ha='center',
                va='center', fontsize=6.5, color='#333333', clip_on=False)
        pos += len(ts)
    ax.tick_params(labelleft=False)
    for s in ax.spines.values():
        s.set_visible(False)

cb = fig.colorbar(im, cax=axc, ticks=np.arange(0.30, 0.91, 0.10))
cb.set_label('macro-F1 (%)', fontsize=8)
cb.set_ticklabels([f'{int(round(t * 100))}' for t in np.arange(0.30, 0.91, 0.10)])
cb.ax.tick_params(labelsize=7, length=2)
cb.outline.set_linewidth(0.6)

fig.text(0.008, 0.012,
         'grey = not observed.   DS7v2: P3 only.',
         fontsize=6.4, color='#555555')

stem = OUT / 'fig11_perf_heatmap'
for ext, kw in (('pdf', {}), ('svg', {}), ('png', {'dpi': 300})):
    fig.savefig(f'{stem}.{ext}', bbox_inches='tight', facecolor='white', **kw)
print('wrote', stem, '{pdf,svg,png}')
print('rows:', NROW, '| P2 cols:', len(PTASKS['P2']), '| P3 cols:',
      len(PTASKS['P3']))
print('row order:', ', '.join(ROWLBL))
print('missing P2 cells:', int(np.isnan(M['P2']).sum()),
      '| missing P3 cells:', int(np.isnan(M['P3']).sum()))
