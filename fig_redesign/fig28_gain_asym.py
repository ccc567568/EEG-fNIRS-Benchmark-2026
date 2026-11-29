"""fig28 REGENERATED from frozen_screening.csv (264 strata, frozen ledger).

Signed fusion gain (F - E) vs modality difficulty asymmetry (N - E).
The honest version: raw Spearman rho is annotated together with the
shared-term permutation null band, making the coupling caveat visible
inside the figure itself rather than only in the text.
"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy import stats as sstats

ROOT = Path('/mnt/d/EEG-fNIRS')
rows = [r for r in csv.DictReader(open(ROOT / 'analysis' / 'frozen_screening.csv', encoding='utf-8'))]
rows = [r for r in rows if r['gain'] and r['asym']]
for r in rows:
    r['gain'] = float(r['gain'])
    r['asym'] = float(r['asym'])

gain = np.array([r['gain'] for r in rows])
asym = np.array([r['asym'] for r in rows])
rho, p = sstats.spearmanr(asym, gain)

# partial spearman controlling E (the shared term)
E = np.array([float(r['E']) for r in rows])


def residualize(x, c):
    # spearman partial via rank residuals
    rx = sstats.rankdata(x)
    rc = sstats.rankdata(c)
    A = np.column_stack([np.ones_like(rc), rc])
    beta = np.linalg.lstsq(A, rx, rcond=None)[0]
    return rx - A @ beta


ra = residualize(asym, E)
rg = residualize(gain, E)
prho, pp = sstats.pearsonr(ra, rg)

# permutation null for the raw correlation under shared-term coupling:
# independently permute F and N across strata, keeping E in place --
# the null isolates the pure mathematical coupling induced by sharing E
# (identical construction to analysis/compute_screening_stats.py)
rng = np.random.default_rng(20261129)
nulls = []
Nv = np.array([float(r['N']) for r in rows])
Fv = np.array([float(r['F']) for r in rows])
n = len(rows)
for _ in range(5000):
    iF = rng.permutation(n)
    iN = rng.permutation(n)
    gg = Fv[iF] - E
    aa = Nv[iN] - E
    nulls.append(sstats.spearmanr(gg, aa)[0])
nulls = np.array(nulls)
q05, q95 = np.percentile(nulls, [5, 95])
p_perm = float((np.sum(np.abs(nulls) >= abs(rho)) + 1) / 5001)

fam_color = {'Shin': '#2c7fb8', 'HEFMI': '#e08214', 'ds007554': '#8073ac', 'TUB': '#4daf4a'}
fig, ax = plt.subplots(figsize=(6.8, 4.6))
for fam, c in fam_color.items():
    sub = [r for r in rows if r['family'] == fam]
    if not sub:
        continue
    ax.scatter([r['asym'] for r in sub], [r['gain'] for r in sub],
               s=22, color=c, alpha=0.75, edgecolor='white', linewidth=0.4, label=f'{fam} (n={len(sub)})', zorder=3)
missing = sorted({r['family'] for r in rows} - set(fam_color))
if missing:
    for fam in missing:
        sub = [r for r in rows if r['family'] == fam]
        ax.scatter([r['asym'] for r in sub], [r['gain'] for r in sub],
                   s=22, color='#666666', alpha=0.6, edgecolor='white', linewidth=0.4, label=f'{fam} (n={len(sub)})', zorder=3)

ax.axhline(0, color='0.4', lw=0.8, zorder=1)
ax.axvline(0, color='0.4', lw=0.8, ls=':', zorder=1)
ax.set_xlabel('modality difficulty asymmetry  $N - E$  (pp): fNIRS-only minus EEG-only reference')
ax.set_ylabel('signed fusion gain  $F - E$  (pp)')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=7, frameon=False, loc='upper left')
txt = (f'raw Spearman $\\rho$ = {rho:.2f} (n={len(rows)})\n'
       f'shared-term permutation null: mean {nulls.mean():.2f}, 90% band [{q05:.2f}, {q95:.2f}]\n'
       f'partial $\\rho$ controlling $E$: {prho:.2f}\n'
       'raw association inside coupling null; cross-dataset validation fails -\n'
       'descriptive screen, not a predictive instrument')
ax.text(0.985, 0.03, txt, transform=ax.transAxes, fontsize=7.2, ha='right', va='bottom',
        bbox=dict(boxstyle='round,pad=0.45', facecolor='#f7f7f7', edgecolor='#cccccc', lw=0.6))
ax.set_title('Signed fusion gain vs modality asymmetry, frozen ledger (264 strata)', fontsize=9, loc='left')
fig.tight_layout()
for suf in ('pdf', 'svg', 'png'):
    fig.savefig(ROOT / 'figures' / f'fig28_gain_asym.{suf}', dpi=300, facecolor='white', bbox_inches='tight')
plt.close(fig)
print(f'raw rho {rho:.3f} p {p:.2e} | null mean {nulls.mean():.3f} band [{q05:.3f},{q95:.3f}] | partial rho {prho:.3f} p {pp:.2e}')
print('saved figures/fig28_gain_asym.{pdf,svg,png}')
