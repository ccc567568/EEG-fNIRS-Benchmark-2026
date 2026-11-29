"""Fig 15: critical-difference (CD) diagram over P2 multimodal strata.

Friedman test + Nemenyi post-hoc critical difference, the standard ranking
summary used in multi-model benchmark audits (Demsar 2006).

Data: analysis/stratum_inventory.csv.  We keep modality=='multimodal',
protocol=='P2', and pool each (model, task) into a rows-weighted mean of
mean_macro_f1.  Models: the top-k by P2 task coverage (natural cut: every
model covering >=5 of the audited tasks -> k=12).  Tasks: every task covered
by >=8 of the selected models -> all 10 tasks.  Missing (model, task) cells
are imputed with the worst TIED rank (mean of leftover positions;
missing-coverage penalty — the two 5-task models, dbstfn_v2 and tsfnet_v2,
each lack the two HEFMI and three DS7 tasks).

Output: figures/fig15_cd_diagram.{pdf,svg,png}
"""
import sys
sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
import csv, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

ROOT = Path(r"D:/EEG-fNIRS")
if not ROOT.exists():
    ROOT = Path("/mnt/d/EEG-fNIRS")
sys.path.insert(0, str(ROOT / "scripts"))
from model_names import disp
ANA = ROOT / "analysis"
OUT = ROOT / "figures"

plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,
 'legend.fontsize':8,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})

# model-family colours -- verbatim copy of fig_efficiency.MCOL so the same
# candidate keeps the same tab20 colour across fig15/fig18/fig22.
CANDS = ['early_concat','late_vote','attn_fusion','cross_attn_v2','dbstfn_v2',
         'tsfnet_v2','asac_net','efnet_v2','efmlnet','he_m2nn','sta_net_v2',
         'tsmmf_v2','efdfnet_v2','tafn','caal_v2','mstfdn_v2',
         'eca_fusion_v2','deepsync_v2']
CANON = {'cross_attn':'cross_attn_v2','caal':'caal_v2','mstfdn':'mstfdn_v2',
         'eca_fusion':'eca_fusion_v2','tsmmf':'tsmmf_v2','efnet':'efnet_v2',
         'deepsync':'deepsync_v2','sta_net':'sta_net_v2','efdfnet':'efdfnet_v2',
         'dygfn':'dygfn_v2','dbstfn':'dbstfn_v2','tsfnet':'tsfnet_v2',
         'cross_attn_v2':'cross_attn_v2'}
PAL = [cm.tab20(i/20) for i in range(20)]
MCOL = {m: PAL[(i*7) % 20] for i, m in enumerate(CANDS)}
MCOL['dygfn_v2'] = PAL[6]        # tab20 slot left unused by CANDS
def mcol(m):
    c = MCOL.get(CANON.get(m, m))
    if c is None:
        print(f'WARN: no MCOL colour for {m}, using grey')
        c = (0.42, 0.42, 0.42, 1.0)
    return c

# ---------------- data -------------------------------------------------------
rows = [r for r in csv.DictReader(open(ANA/'stratum_inventory.csv', encoding='utf-8'))
        if r['modality'] == 'multimodal' and r['protocol'] == 'P2']

acc = defaultdict(lambda: [0.0, 0.0])
for r in rows:
    if r['mean_macro_f1'] in ('', 'None') or r['rows'] in ('', 'None'):
        continue
    w, v = float(r['rows']), float(r['mean_macro_f1'])
    a = acc[(r['model'], r['task'])]
    a[0] += w * v
    a[1] += w
perf = {k: s / w for k, (s, w) in acc.items() if w > 0}

cover = defaultdict(set)
for m, t in perf:
    cover[m].add(t)
sel = [m for m in sorted(cover, key=lambda m: (-len(cover[m]), m))
       if len(cover[m]) >= 5]          # natural cut inside k~12-16
k = len(sel)
tcover = defaultdict(set)
for (m, t) in perf:
    if m in sel:
        tcover[t].add(m)
tasks = sorted(t for t, ms in tcover.items() if len(ms) >= 8)
N = len(tasks)
print(f'selected k={k} models (P2 task coverage >=5 of {sorted(tcover)}); '
      f'tasks with >=8 covered models: N={N} -> {tasks}')
print('model task coverage:', {m: len(cover[m]) for m in sel})

# rank matrix (rows = tasks, cols = models); best f1 -> rank 1, ties average;
# missing cell -> worst TIED rank = mean of the leftover positions
# (n_obs+1..k), so the penalty is identical to ranking a bottom tie and
# stays consistent inside friedmanchisquare's own re-ranking.
R = np.empty((N, k))
n_miss = 0
for i, t in enumerate(tasks):
    vals = np.array([perf.get((m, t), np.nan) for m in sel])
    obs = ~np.isnan(vals)
    rk = stats.rankdata(-vals[obs])
    R[i, obs] = rk
    n_obs = int(obs.sum())
    if k - n_obs > 0:
        miss_rank = float(np.mean(np.arange(n_obs + 1, k + 1)))
        R[i, ~obs] = miss_rank
        n_miss += k - n_obs
print(f'missing (model,task) cells imputed with worst tied rank '
      f'(mean of leftover positions, 11.5 for n_obs=10, k={k}; '
      f'missing-coverage penalty): n_miss={n_miss} of {N*k}')

fstat, p = stats.friedmanchisquare(*[R[:, j] for j in range(k)])
q = float(stats.studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2.0))
CD = q * math.sqrt(k * (k + 1) / (6.0 * N))
avg = {sel[j]: float(R[:, j].mean()) for j in range(k)}
print(f'Friedman chi2 = {fstat:.3f}, p = {p:.3e}  (N={N} tasks, k={k} models)')
print(f'Nemenyi q_0.05 = {q:.3f}  ->  CD = {CD:.3f}')
for m, a in sorted(avg.items(), key=lambda kv: kv[1]):
    print(f'  {m:<15s} avg rank {a:.2f}')

# maximal contiguous groups whose rank span < CD ("not significantly different")
srt = sorted(avg.items(), key=lambda kv: kv[1])
cliques = []
for i in range(k):
    j = i
    while j + 1 < k and srt[j + 1][1] - srt[i][1] < CD:
        j += 1
    if j > i:
        cliques.append([i, j])
cliques = [c for c in cliques
           if not any(d is not c and d[0] <= c[0] and d[1] >= c[1] for d in cliques)]
cliques.sort(key=lambda c: (srt[c[0]][1], -srt[c[1]][1]))
print('non-significant groups (span<CD):',
      [(srt[i][0], srt[j][0]) for i, j in cliques])

# ---------------- figure -----------------------------------------------------
fig, ax = plt.subplots(figsize=(7.0, 2.8))
fig.canvas.draw()
rnd = fig.canvas.get_renderer()

lo, hi = 0.4, k + 0.6
ax.hlines(0, lo, hi, color='#333333', lw=0.9)
for i in range(1, k + 1):                       # integer ticks + numbers below
    ax.plot([i, i], [0, -0.05], color='#555555', lw=.6)
    ax.text(i, -0.085, str(i), ha='center', va='top', fontsize=8,
            color='#333333',
            bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 0.6},
            zorder=5)

# alternate labels above/below; greedy multi-level packing per side to avoid
# horizontal text collisions (label widths measured from the real renderer)
def measured_widths(names):
    txt = [ax.text(0, -5, n, fontsize=7.5) for n in names]
    fig.canvas.draw()
    inv = ax.transData.inverted()
    w = [(t.get_window_extent(rnd).transformed(inv).x1
          - t.get_window_extent(rnd).transformed(inv).x0) for t in txt]
    for t in txt:
        t.remove()
    return w

names = [disp(m) for m, _ in srt]
widths = measured_widths(names)

LBL0 = {'up': 0.16, 'down': 0.30}   # down side starts below the number band
LSTEP = 0.155                       # vertical step between label levels
GAP_TXT, GAP_CON = 0.12, 0.16  # text-text gap, connector-text gap
labels = []                    # per-label dict: tick, w, lev, cx, side, elbow
for idx, (m, rk) in enumerate(srt):
    side = 'up' if idx % 2 == 0 else 'down'
    lab = {'name': disp(m), 'mid': m, 'tick': rk, 'w': widths[idx], 'lev': 0,
           'cx': rk, 'side': side, 'elbow': False}
    lab['lev'] = next(
        lev for lev in range(k)
        if all(abs(rk - o['cx']) > (widths[idx] + o['w']) / 2 + GAP_TXT
               for o in labels if o['side'] == side and o['lev'] == lev))
    labels.append(lab)

# a connector is the vertical tick->label segment; its blocked footprint also
# covers the elbow run.  While a higher connector passes through a lower
# label's footprint, shift that label's text sideways (it keeps its level and
# gains a short horizontal elbow to its tick).
def footprint(o):
    a, b = o['cx'] - o['w'] / 2, o['cx'] + o['w'] / 2
    if o['elbow']:
        a, b = min(a, o['tick']), max(b, o['tick'])
    return a, b

for _ in range(3 * k):
    moved = False
    for h in sorted(labels, key=lambda o: -o['lev']):
        if h['lev'] == 0:
            continue
        for t in labels:
            if t is h or t['side'] != h['side'] or t['lev'] >= h['lev']:
                continue
            a, b = footprint(t)
            if not (a - GAP_CON < h['tick'] < b + GAP_CON):
                continue
            # hang t's text entirely on the side of its own tick that faces
            # away from the blocking connector; the elbow then runs at the
            # label level between tick and text edge.
            if t['tick'] < h['tick']:
                t['cx'] = t['tick'] - 0.05 - t['w'] / 2
            else:
                t['cx'] = t['tick'] + 0.05 + t['w'] / 2
            t['elbow'] = True
            moved = True
    if not moved:
        break
# report any residual conflicts (none expected)
for h in labels:
    for t in labels:
        if t is h or t['side'] != h['side'] or t['lev'] >= h['lev']:
            continue
        a, b = footprint(t)
        if a < h['tick'] < b:
            print(f'WARN: connector of {h["name"]} crosses {t["name"]}')

for lab in labels:
    sgn = 1 if lab['side'] == 'up' else -1
    yl = sgn * (LBL0[lab['side']] + lab['lev'] * LSTEP)   # text center height
    if lab['elbow']:
        ex = lab['cx'] + (lab['w'] / 2 if lab['tick'] > lab['cx']
                          else -lab['w'] / 2)
        ax.plot([lab['tick'], lab['tick'], ex],
                [sgn * 0.03, yl, yl], color='#555555', lw=.55, zorder=2)
    else:
        ax.plot([lab['tick'], lab['tick']],
                [sgn * 0.03, yl - sgn * 0.055], color='#555555', lw=.55,
                zorder=2)
    ax.text(lab['cx'], yl, lab['name'], ha='center', va='center',
            fontsize=7.5, color=mcol(lab['mid']), fontweight='bold')
    ax.plot([lab['tick']], [0], marker='|', ms=7, color='#333333', mew=1.2)
up_max = LBL0['up'] + max((o['lev'] for o in labels if o['side'] == 'up'),
                          default=0) * LSTEP
down_max = LBL0['down'] + max((o['lev'] for o in labels
                              if o['side'] == 'down'), default=0) * LSTEP

# clique bars stacked above the upper labels
bar_gap, bar_h = 0.18, 0.10
bar_lvls = {}
for i, j in cliques:
    x0, x1 = srt[i][1], srt[j][1]
    lev = 0
    while any(not (x0 > b1 + bar_gap or x1 < b0 - bar_gap)
              for b0, b1 in bar_lvls.get(lev, [])):
        lev += 1
    bar_lvls.setdefault(lev, []).append((x0, x1))
    y = (up_max + 0.16) + lev * bar_h
    ax.plot([x0, x1], [y, y], color='#444444', lw=2.0, solid_capstyle='butt')
    ax.plot([x0, x0], [y - 0.025, y + 0.025], color='#444444', lw=0.9)
    ax.plot([x1, x1], [y - 0.025, y + 0.025], color='#444444', lw=0.9)
top_bars = up_max + 0.16 + max(bar_lvls.keys() or [0]) * bar_h + 0.05

# CD legend segment, top-left
cy = top_bars + 0.10
ax.plot([lo, lo + CD], [cy, cy], color='#444444', lw=2.0,
        solid_capstyle='butt')
ax.plot([lo, lo], [cy - 0.025, cy + 0.025], color='#444444', lw=0.9)
ax.plot([lo + CD, lo + CD], [cy - 0.025, cy + 0.025], color='#444444', lw=0.9)
ax.text(lo + CD / 2, cy + 0.045, f'CD = {CD:.2f}  (Nemenyi, 5%)',
        ha='center', va='bottom', fontsize=7.5, color='#333333')

# faint vertical guides at integer ranks (behind axis, labels and bars)
for i in range(1, k + 1):
    ax.plot([i, i], [-(down_max + 0.24), cy + 0.10],
            color='#e6e8eb', lw=.5, zorder=0)

ax.set_xlim(0.0, k + 1.0)
ax.set_ylim(-(down_max + 0.30), cy + 0.16)
ax.axis('off')
fig.tight_layout()
for suf in ('pdf', 'svg', 'png'):
    fig.savefig(OUT / f'fig15_cd_diagram.{suf}', dpi=300,
                facecolor='white', bbox_inches='tight')
print('wrote figures/fig15_cd_diagram.{pdf,svg,png}')
