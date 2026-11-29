"""Fig 13 -- protocol-inflation ranking (dumbbell plot).

For every multimodal model that has BOTH a P1 (window-mixed) and a P2
(session-held-out) stratum in stratum_inventory.csv, plot the rows-weighted
mean macro-F1 under each protocol. P1 = dark-blue circle, P1t (trial-grouped,
when present) = cyan square, P2 = orange circle; a thin grey line connects
P1 -> P2 and the right margin annotates the inflation gap (P1-P2) x 100.
Models are sorted by gap, largest at top.

Data: analysis/stratum_inventory.csv (modality=='multimodal', rows-weighted).
"""
import sys
sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import csv
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model_names import disp
ROOT = HERE if (HERE/'analysis'/'stratum_inventory.csv').exists() else HERE.parent
CSV = ROOT/'analysis'/'stratum_inventory.csv'
OUT = ROOT/'figures'

plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,
 'legend.fontsize':8,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})

C_P1='#1B3D6E'; C_P1T='#17BECF'; C_P2='#E08214'; GREY='#BBBBBB'; DARK='#333333'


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
    mm = [r for r in rows if r['modality'] == 'multimodal']
    s = wavg(mm, ['model','protocol'], 'mean_macro_f1')
    vals = {}
    for (m, p), v in s.items():
        vals.setdefault(m, {})[p] = v
    vals = {m: d for m, d in vals.items() if 'P1' in d and 'P2' in d}
    order = sorted(vals, key=lambda m: vals[m]['P1']-vals[m]['P2'], reverse=True)

    n = len(order)
    ypos = np.arange(n)[::-1]                  # row 0 (max gap) at top
    names = [disp(m) for m in order]

    fig, ax = plt.subplots(figsize=(6.5,5))
    for s_ in ('top','right'): ax.spines[s_].set_visible(False)
    ax.tick_params(direction='out', length=3, width=.8)
    ax.grid(axis='x', ls=':', lw=.5, color='#DDDDDD', zorder=0)

    GAPX = 1.135                               # right annotation column
    for y, m in zip(ypos, order):
        d = vals[m]
        p1, p2 = d['P1'], d['P2']
        p1t = d.get('P1t')
        # connector + markers
        ax.plot([p1,p2],[y,y], color=GREY, lw=1.0, zorder=1,
                solid_capstyle='round')
        ax.plot(p1, y, marker='o', ms=6.0, mfc=C_P1, mec='black', mew=.6,
                zorder=3)
        if p1t is not None:
            ax.plot(p1t, y, marker='s', ms=5.2, mfc=C_P1T, mec='black',
                    mew=.6, zorder=3)
        ax.plot(p2, y, marker='o', ms=6.0, mfc=C_P2, mec='black', mew=.6,
                zorder=3)
        ax.text(GAPX, y, f"{(p1-p2)*100:.1f}", ha='right', va='center',
                fontsize=7.5, color=DARK)

    ax.text(GAPX, n-0.35, 'gap\n(pp)', ha='right', va='bottom', fontsize=7,
            color=DARK, linespacing=1.1)

    ax.set_yticks(ypos); ax.set_yticklabels(names)
    ax.set_ylim(-0.6, n+0.4)
    ax.set_xlim(0.32, 1.15)
    ax.set_xlabel('mean macro-F1 (rows-weighted, multimodal strata)')
    ax.set_title('P1 window-mixed vs P2 session-held-out')

    leg = [Line2D([],[],marker='o',color='w',mfc=C_P1,mec='black',ms=6,label='P1'),
           Line2D([],[],marker='s',color='w',mfc=C_P1T,mec='black',ms=5.4,label='P1t'),
           Line2D([],[],marker='o',color='w',mfc=C_P2,mec='black',ms=6,label='P2'),
           Line2D([],[],color=GREY,lw=1.0,label='gap = P1$-$P2 (pp)')]
    ax.legend(handles=leg, loc='upper center', bbox_to_anchor=(0.5,-0.10),
              ncol=4, frameon=False, handletextpad=.4, columnspacing=1.2)

    for suf in ('pdf','svg','png'):
        fig.savefig(OUT/f'fig13_inflation_rank.{suf}', dpi=300,
                    facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print('saved fig13_inflation_rank.{pdf,svg,png}')
    print(f'models plotted: {n}')
    g = lambda m: (vals[m]['P1']-vals[m]['P2'])*100
    print('max gap:', order[0], f"{g(order[0]):.1f} pp",
          '| min gap:', order[-1], f"{g(order[-1]):.1f} pp")


if __name__ == '__main__':
    main()
