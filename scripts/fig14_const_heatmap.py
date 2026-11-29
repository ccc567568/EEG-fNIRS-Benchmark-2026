"""Fig 14 -- constant-prediction-rate heatmap (model x task, P2 protocol).

For session-held-out (P2) multimodal strata, compute the rows-weighted mean
of `constant_rate` per (model, task) cell and render a Reds heatmap on the
0-1 scale; each cell is annotated with white text on dark fills / dark text
on light fills, and missing cells are flat light grey with no symbol
(grey = not applicable / not observed).  Columns with no observation at all
(DS7v2 under P2) are dropped; dataset-group headers keep the remaining
columns navigable.  Rows use the SAME ordering key as fig11 (coverage family
by unobserved-P2-task count, then P2 global rows-weighted mean macro-F1
descending) so the two heatmaps are directly comparable row-by-row; the
purple strip on the left marks the same coverage bands.

Data: analysis/stratum_inventory.csv (modality=='multimodal', protocol=='P2',
rows-weighted).
"""
import sys
sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import csv
from pathlib import Path
from collections import defaultdict
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model_names import disp
ROOT = HERE if (HERE/'analysis'/'stratum_inventory.csv').exists() else HERE.parent
CSV = ROOT/'analysis'/'stratum_inventory.csv'
OUT = ROOT/'figures'

GREY = '#e6e6e6'                       # missing cells (both heatmap figures)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,
 'legend.fontsize':8,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})

# canonical task order grouped by dataset family (same as fig11)
TASK_GROUPS = [
    ('A',     ['MA', 'MI']),
    ('B',     ['WG', 'NBACK', 'DSR']),
    ('HEFMI', ['HEFMI_N', 'HEFMI_P']),
    ('DS7',   ['DS7_FULL', 'DS7_NBACK', 'DS7_NBMA']),
    ('DS7v2', ['DS7V2_FULL', 'DS7V2_NBACK', 'DS7V2_NBMA']),
]


def wavg(rows, keys, val):
    """Rows-weighted mean of `val`, grouped by `keys` (stdlib csv version)."""
    acc = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        x = r.get(val)
        if x in ('', 'None', None):
            continue
        k = tuple(r[kk] for kk in keys)
        acc[k][0] += float(r['rows'])*float(x)
        acc[k][1] += float(r['rows'])
    return {k: s/w for k, (s, w) in acc.items() if w}


def main():
    rows = list(csv.DictReader(open(CSV, encoding='utf-8')))
    mm2 = [r for r in rows if r['modality']=='multimodal' and r['protocol']=='P2']
    mm  = [r for r in rows if r['modality']=='multimodal'
           and r['protocol'] in ('P2','P3')]

    cell = wavg(mm2, ['model','task'], 'constant_rate')
    f1   = wavg(mm,  ['model','task','protocol'], 'mean_macro_f1')

    # ---- row order: identical key to fig11 --------------------------------
    # fig11's P2 panel keeps a dataset block when >=1 of its tasks has a P2
    # observation; within a kept block every task observed under either
    # protocol is a column.  Reproduce that column set here so the missing-
    # count key is computed on exactly the same tasks.
    f1_tasks_any = {t for (m, t, p) in f1}
    p2f_tasks = {t for (m, t, p) in f1 if p == 'P2'}
    p2tasks = [t for g, ts in TASK_GROUPS for t in ts
               if t in f1_tasks_any and any(u in p2f_tasks for u in ts)]

    def n_miss(model):
        return sum(1 for t in p2tasks if (model, t, 'P2') not in f1)

    def gmean(model, proto):
        num = den = 0.0
        for r in mm:
            if r['model'] != model or r['protocol'] != proto:
                continue
            x = r.get('mean_macro_f1')
            if x in ('', 'None', None):
                continue
            num += float(r['rows'])*float(x)
            den += float(r['rows'])
        return num/den if den else -np.inf

    models = sorted({m for m, _, _ in f1} | {m for m, _ in cell},
                    key=lambda m: (n_miss(m), -gmean(m, 'P2'),
                                   -gmean(m, 'P3'), m))
    BAND = [0 if n_miss(m) == 0 else 1 for m in models]
    BAND_LBL = {0: 'complete', 1: 'partial'}

    # ---- columns: P2 tasks with >=1 observed constant-rate cell, grouped --
    tasks_with_data = {t for _, t in cell}
    groups = [(g, [t for t in ts if t in tasks_with_data])
              for g, ts in TASK_GROUPS]
    groups = [(g, ts) for g, ts in groups if ts]
    cols = [t for _, ts in groups for t in ts]

    names = [disp(m) for m in models]
    Z = np.array([[cell.get((m, t), np.nan) for t in cols] for m in models])
    Zm = np.ma.masked_invalid(Z)
    NROW, NCOL = Z.shape

    # ---- plot -------------------------------------------------------------
    cmap = matplotlib.colormaps['Reds'].copy()
    cmap.set_bad(GREY)
    band_cmap = ListedColormap(['#5b4a8a', '#b3a4d4'])

    fig = plt.figure(figsize=(5.4, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.42, NCOL, 0.5],
                          left=0.14, right=0.90, top=0.905, bottom=0.13,
                          wspace=0.05)
    axb = fig.add_subplot(gs[0])
    ax  = fig.add_subplot(gs[1], sharey=axb)
    axc = fig.add_subplot(gs[2])

    axb.imshow(np.asarray(BAND).reshape(-1, 1), cmap=band_cmap, vmin=0,
               vmax=1, aspect='auto', interpolation='nearest')
    axb.set_xlim(-0.5, 0.5)
    axb.set_xticks([])
    axb.set_yticks(range(NROW))
    axb.set_yticklabels(names, fontsize=6.4)
    axb.tick_params(which='both', length=0, pad=2)
    for s_ in axb.spines.values():
        s_.set_visible(False)
    bpos = {}
    for i, b in enumerate(BAND):
        bpos.setdefault(b, [i, i])
        bpos[b][1] = i
    for b, (i0, i1) in sorted(bpos.items()):
        axb.text(0, (i0 + i1)/2.0, BAND_LBL[b], rotation=90, ha='center',
                 va='center', fontsize=5.3, color='white')

    im = ax.imshow(Zm, cmap=cmap, vmin=0, vmax=1, aspect='auto',
                   interpolation='nearest')

    for i in range(NROW):
        for j in range(NCOL):
            v = Z[i, j]
            if not np.isfinite(v):
                continue                       # missing: bare grey, no text
            r, g_, b_, _ = cmap(v)
            lum = 0.299*r + 0.587*g_ + 0.114*b_
            ax.text(j, i, f"{v*100:.0f}", ha='center', va='center',
                    fontsize=5.4, color='white' if lum < 0.45 else '#1a1a1a')

    # cell grid + dataset-group separators/headers (as in fig11)
    ax.set_xticks(np.arange(-.5, NCOL, 1), minor=True)
    ax.set_yticks(np.arange(-.5, NROW, 1), minor=True)
    ax.grid(which='minor', color='white', lw=.6)
    bounds = np.cumsum([len(ts) for _, ts in groups])[:-1] - 0.5
    for bb in bounds:
        ax.axvline(bb, color='white', lw=2.2)
    band_edges = [i - 0.5 for i in range(1, NROW) if BAND[i] != BAND[i-1]]
    for y in band_edges:
        ax.axhline(y, color='#444444', lw=1.1)
        axb.axhline(y, color='#444444', lw=1.1)
    pos = 0
    for g, ts in groups:
        ax.text(pos + (len(ts) - 1)/2.0, -0.85, g, ha='center', va='center',
                fontsize=6.5, color='#333333', clip_on=False)
        pos += len(ts)

    ax.set_xticks(range(NCOL))
    ax.set_xticklabels(cols, rotation=90, fontsize=6)
    ax.tick_params(which='both', length=0, pad=2)
    ax.tick_params(labelleft=False)
    ax.set_title('P2 constant-prediction rate (%)',
                 fontsize=9.5, pad=15)
    for s_ in ax.spines.values():
        s_.set_visible(False)

    cb = fig.colorbar(im, cax=axc, ticks=np.arange(0, 1.01, 0.2))
    cb.set_label('constant-prediction rate', fontsize=8)
    cb.set_ticklabels([f'{int(round(t*100))}' for t in np.arange(0, 1.01, 0.2)])
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_linewidth(0.6)

    fig.text(0.008, 0.012, 'grey = not observed.',
             fontsize=6.4, color='#555555')

    for suf in ('pdf','svg','png'):
        fig.savefig(OUT/f'fig14_const_heatmap.{suf}', dpi=300,
                    facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print('saved fig14_const_heatmap.{pdf,svg,png}')
    print('row order:', ', '.join(names))
    print(f'cells: {NROW} models x {NCOL} tasks,',
          f'{int(np.isfinite(Z).sum())} filled')
    i, j = np.unravel_index(np.nanargmax(Z), Z.shape)
    print('highest const:', models[i], 'x', cols[j], f"{Z[i,j]*100:.1f}%")


if __name__ == '__main__':
    main()
