"""Fig24 + stats -- model scale vs performance (leakage-aware protocols).

Question: does bigger model help? Per (teacher, task) within P2_session_aware:
mean test_macro_f1 vs n_params. Second panel: per task, params of the best-F1
model vs per-task window count -> "what data scale fits what model scale".

Inputs : runs_merged.jsonl (all machines merged)
Outputs: stats/model_scale.csv, stats/model_scale_summary.md,
         figures/fig24_model_scale.{pdf,svg,png}
"""
import json, csv, math
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
MERGED = ROOT / "runs_merged.jsonl"
OUTCSV = ROOT / "stats" / "model_scale.csv"
OUTMD = ROOT / "stats" / "model_scale_summary.md"
OUTFIG = ROOT / "figures"

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'text.usetex': False, 'font.size': 9,
                     'axes.labelsize': 9, 'axes.titlesize': 10, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': .8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                     'axes.unicode_minus': False, 'savefig.facecolor': 'white'})

# per-task window totals (frozen dataset cards, verified 2026-10)
TASK_WIN = {'MA': 17400, 'MI': 17400, 'WG': 13000, 'DSR': 13000, 'NBACK': 13000,
            'DS7_MA': 4200, 'DS7_MI': 4200, 'DS7_NBACK': 4200, 'DS7_NBMA': 4200,
            'DS7_ACT': 4200, 'DS7_PASS': 4200, 'DS7_FULL': 4200,
            'DS7V2_FULL': 4200, 'DS7V2_NBACK': 4200, 'DS7V2_NBMA': 4200,
            'HEFMI_N': 4400, 'HEFMI_P': 4400}
TASK_FAM = {t: 'datasetA' for t in ('MA', 'MI')}
TASK_FAM.update({t: 'datasetB' for t in ('WG', 'DSR', 'NBACK')})
TASK_FAM.update({t: 'ds007554' for t in TASK_WIN if t.startswith('DS7')})
TASK_FAM.update({t: 'hefmi' for t in ('HEFMI_N', 'HEFMI_P')})
FAM_COL = {'datasetA': '#315E91', 'datasetB': '#4aa3c7',
           'ds007554': '#e07b39', 'hefmi': '#3a7d5c'}

PROTO = 'P2_session_aware'
P2_FAMILY = {'P2_session_aware', 'P2_session'}
agg = defaultdict(lambda: {'f1': [], 'np': set(), 'n': 0})
for l in open(MERGED, encoding='utf-8'):
    r = json.loads(l)
    if r.get('protocol') not in P2_FAMILY:
        continue
    t, tk = r.get('teacher'), r.get('task')
    f = r.get('test_macro_f1')
    if not t or f is None:
        continue
    a = agg[(t, tk)]
    a['f1'].append(float(f)); a['n'] += 1
    if r.get('n_params'):
        a['np'].add(int(r['n_params']))

rows = []
for (t, tk), a in agg.items():
    if not a['np'] or a['n'] < 3:
        continue
    rows.append({'model': t, 'task': tk, 'fam': TASK_FAM.get(tk, '?'),
                 'n_params': int(np.median(sorted(a['np']))),
                 'f1': float(np.mean(a['f1'])), 'n_runs': a['n']})

with open(OUTCSV, 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=['model', 'task', 'fam', 'n_params', 'f1', 'n_runs'])
    w.writeheader(); w.writerows(rows)

# ---------- panel A data: per (model,task) point ----------
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
ax = axes[0]
for s_ in ('top', 'right'):
    ax.spines[s_].set_visible(False)
ax.grid(ls=':', lw=.5, color='#DDDDDD', zorder=0)
for r in rows:
    ax.plot(math.log10(r['n_params']), r['f1'], 'o', ms=5,
            color=FAM_COL.get(r['fam'], '#888'), mec='black', mew=.4, zorder=3)
# size-bucket mean trendline
BUCKETS = [('<10K', 1, 1e4), ('10-100K', 1e4, 1e5), ('0.1-1M', 1e5, 1e6),
           ('1-10M', 1e6, 1e7), ('>10M', 1e7, 1e12)]
bx, by, bn = [], [], []
for nm, lo, hi in BUCKETS:
    v = [r['f1'] for r in rows if lo <= r['n_params'] < hi]
    if v:
        mid = math.sqrt(max(lo, 50) * min(hi, 2e8))
        bx.append(math.log10(mid)); by.append(np.mean(v)); bn.append((nm, len(v)))
ax.plot(bx, by, '-', color='#333333', lw=1.4, marker='s', ms=5, mfc='white', zorder=4,
        label='bucket mean')
ax.set_xscale('linear')
ax.set_xticks([2, 3, 4, 5, 6, 7, 8])
ax.set_xticklabels(['$10^2$', '$10^3$', '$10^4$', '$10^5$', '$10^6$', '$10^7$', '$10^8$'])
ax.set_xlabel('trainable parameters (log scale)')
ax.set_ylabel('mean macro-F1, session-held-out (P2)')
ax.set_title('(a) performance vs model scale')

# ---------- panel B: task x size-bucket F1 heatmap ----------
ax2 = axes[1]
by_task = defaultdict(list)
for r in rows:
    by_task[r['task']].append(r)
tasks_sorted = sorted([t for t in by_task if t in TASK_WIN and len(by_task[t]) >= 4],
                      key=lambda t: TASK_WIN[t])
bnames = [b[0] for b in BUCKETS]
M = np.full((len(tasks_sorted), len(BUCKETS)), np.nan)
for i, tk in enumerate(tasks_sorted):
    for j, (nm, lo, hi) in enumerate(BUCKETS):
        v = [r['f1'] for r in by_task[tk] if lo <= r['n_params'] < hi]
        if v:
            M[i, j] = np.mean(v)
im = ax2.imshow(M, aspect='auto', cmap='viridis', vmin=np.nanmin(M), vmax=np.nanmax(M))
best_j = np.nanargmax(M, axis=1)
for i in range(len(tasks_sorted)):
    for j in range(len(BUCKETS)):
        if np.isnan(M[i, j]):
            continue
        ax2.text(j, i, f'{M[i,j]:.2f}', ha='center', va='center', fontsize=6.6,
                 color='white' if M[i, j] < np.nanmax(M) * 0.82 else '#222222',
                 fontweight='bold' if j == best_j[i] else 'normal')
        if j == best_j[i]:
            ax2.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                        edgecolor='#A50F15', lw=1.4))
ax2.set_xticks(range(len(BUCKETS))); ax2.set_xticklabels(bnames, fontsize=7.5)
ax2.set_yticks(range(len(tasks_sorted)))
ax2.set_yticklabels([f'{t}  ({TASK_WIN[t]//1000}k)' if TASK_WIN[t] >= 10000 else
                     f'{t}  ({TASK_WIN[t]/1000:.1f}k)' for t in tasks_sorted], fontsize=7.5)
# dataset-family grouping: white separators + coloured row labels
prev = None
for i, tk in enumerate(tasks_sorted):
    fam = TASK_FAM.get(tk, '?')
    if prev is not None and fam != prev:
        ax2.axhline(i - 0.5, color='white', lw=2.6, zorder=5)
    prev = fam
for lab, tk in zip(ax2.get_yticklabels(), tasks_sorted):
    lab.set_color(FAM_COL.get(TASK_FAM.get(tk, '?'), '0.3'))

ax2.set_xlabel('model size bucket')
ax2.set_title('(b) best scale per task (sorted by data size)')
cb = fig.colorbar(im, ax=ax2, fraction=.035, pad=.02)
cb.set_label('macro-F1', fontsize=7.5); cb.ax.tick_params(labelsize=7)

handles = [plt.Line2D([], [], marker='o', color='w', mfc=c, mec='black', ms=6, label=k)
           for k, c in FAM_COL.items()]
handles.append(plt.Line2D([], [], color='#333', marker='s', mfc='white', ms=5, label='bucket mean'))
axes[0].legend(handles=handles, loc='upper left', frameon=False, fontsize=7)

fig.tight_layout()
for suf in ('pdf', 'svg', 'png'):
    fig.savefig(OUTFIG / f'fig24_model_scale.{suf}', dpi=300, facecolor='white', bbox_inches='tight')
plt.close(fig)

# ---------- summary text ----------
out = open(OUTMD, 'w', encoding='utf-8')
out.write('cells=%d, proto=%s\n' % (len(rows), PROTO))
by_size = defaultdict(list)
for r in rows:
    p = r['n_params']
    b = '<10K' if p < 1e4 else '10-100K' if p < 1e5 else '0.1-1M' if p < 1e6 else '1-10M' if p < 1e7 else '>10M'
    by_size[b].append(r['f1'])
for b in ('<10K', '10-100K', '0.1-1M', '1-10M', '>10M'):
    v = by_size[b]
    if v: out.write('%-9s n=%3d meanF1=%.3f max=%.3f\n' % (b, len(v), np.mean(v), max(v)))
# per task best-model params
out.write('\nbest-model params per task:\n')
for tk in tasks_sorted:
    rs = by_task[tk]
    b = max(rs, key=lambda r: r['f1']); wo = min(rs, key=lambda r: r['f1'])
    out.write('  %-12s win=%6d best=%-16s %8d p %.3f | worst=%-16s %8d p %.3f\n'
              % (tk, TASK_WIN[tk], b['model'], b['n_params'], b['f1'], wo['model'], wo['n_params'], wo['f1']))
out.close()
print('wrote', OUTCSV.name, OUTMD.name, 'fig24_model_scale.* cells=', len(rows))
