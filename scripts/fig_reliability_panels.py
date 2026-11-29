"""fig05 expanded: one reliability triplet per dataset family.

Extracted and generalized from the fig05_wg_reliability block inside
scripts/render_figures.py (which rendered a single WG / HE-M2NN triplet).
Each column keeps the original three-panel semantics, restyled after the
paired-comparison conventions of subject-wise benchmark figures (paired
slope graphs, dot/lollipop rate markers, delta strips with mean-CI
diamonds):
  (a) Performance       per-participant paired macro-F1, reference vs
                        fusion, drawn as a slope chart (one line per
                        participant) with the cohort mean and its
                        participant-bootstrap 95% interval emphasized
  (b) Output behavior   constant-prediction job fractions as lollipop
                        markers with value labels
  (c) Participant gains per-participant paired deltas as a horizontal
                        dot strip + mean/CI diamond, win-rate annotated

Column = dataset family (datasetA / datasetB / ds007554 / hefmi).
Selection prefers own-EEG-arm paired contrasts (analysis key
'own_architecture_P2'); a family without one falls back to the
best-coverage dual-reference stratum ('dual_reference_all_strata',
vs_EEG: fusion minus EEGNet reference); a family with neither is drawn
'n/a'. Coverage = participants, then matched job pairs; remaining ties
are broken by fixed preference orders -- never by effect size. Every
choice is printed at run time.

Source: analysis/paper_analysis.json (frozen snapshot statistics only).
Output: figures/fig05_wg_reliability.{pdf,svg,png} at dpi=300.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--analysis', type=Path,
                    default=ROOT / 'analysis' / 'paper_analysis.json')
parser.add_argument('--out', type=Path, default=ROOT / 'figures')
parser.add_argument('--stem', default='fig05_wg_reliability')
parser.add_argument('--matplotlib-path', type=Path)
args = parser.parse_args()
if args.matplotlib_path:
    sys.path.insert(0, str(args.matplotlib_path))
try:
    import matplotlib
except ImportError:  # local Windows fallback: uv-cached matplotlib build
    sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
    import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_names import disp

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'text.usetex': False, 'font.size': 9,
                     'axes.labelsize': 9, 'axes.titlesize': 10, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': .8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                     'axes.unicode_minus': False, 'savefig.facecolor': 'white'})

NAVY = '#315E91'          # fusion / candidate marks, mean markers
LIGHT = '#a9c4dd'         # reference marks, participant dots
GREY = '#777777'          # secondary text, declining participants
GRID = '#dcdcdc'

FAMILIES = ['datasetA', 'datasetB', 'ds007554', 'hefmi']
FAMILY_LABEL = {'datasetA': 'datasetA', 'datasetB': 'datasetB',
                'ds007554': 'ds007554', 'hefmi': 'hefmi'}
# Fixed tie-break orders used only after coverage (subjects, then matched
# job pairs) is exhausted. he_m2nn heads the list because it was the model
# illustrated in the original single-column figure; dual-reference
# candidates follow the fig04 illustration order.
OWN_MODEL_PREF = ['he_m2nn', 'efmlnet', 'tafn']
DUAL_CAND_PREF = ['early_concat', 'late_vote', 'cross_attn_v2', 'attn_fusion']

data = json.loads(args.analysis.read_text(encoding='utf-8'))


def pref_index(value, order):
    return order.index(value) if value in order else len(order)


def pick_own(family):
    """Best-coverage own-EEG-arm contrast for a dataset family, or None."""
    pool = [r for r in data['own_architecture_P2'] if r['dataset'] == family]
    if not pool:
        return None
    pool.sort(key=lambda r: (-r['stats']['subjects'],
                             -r['stats']['matched_job_pairs'],
                             pref_index(r['model'], OWN_MODEL_PREF),
                             r['task']))
    return pool[0]


def pick_dual(family):
    """Best-coverage dual-reference stratum (vs EEGNet) for a family, or None."""
    pool = [r for r in data['dual_reference_all_strata'] if r['dataset'] == family]
    if not pool:
        return None
    pool.sort(key=lambda r: (-r['vs_EEG']['subjects'],
                             -r['vs_EEG']['matched_job_pairs'],
                             pref_index(r['candidate'], DUAL_CAND_PREF),
                             r['task'], r['protocol']))
    return pool[0]


def decorate(ax):
    for side, sp in ax.spines.items():
        sp.set_visible(side in ('left', 'bottom'))
    ax.tick_params(direction='out', length=3, width=.8)
    ax.grid(axis='y', color=GRID, ls=':', lw=.6)
    ax.set_axisbelow(True)


# ---- column selection -----------------------------------------------------
columns = []
for fam in FAMILIES:
    own = pick_own(fam)
    if own is not None:
        columns.append({'family': fam, 'kind': 'own',
                        'model': own['model'], 'task': own['task'],
                        'stats': own['stats'], 'ref_label': 'EEG arm',
                        'proto': 'P2', 'code_sig': own['code_sig'],
                        'seeds': own.get('seeds', []),
                        'note': 'fusion minus own EEG arm'})
        continue
    dual = pick_dual(fam)
    if dual is not None:
        columns.append({'family': fam, 'kind': 'dual',
                        'model': dual['candidate'], 'task': dual['task'],
                        'stats': dual['vs_EEG'], 'ref_label': 'EEGNet',
                        'proto': dual['protocol'], 'code_sig': dual['code_sig'],
                        'seeds': dual.get('seeds', []),
                        'note': 'SUBSTITUTED: no own-EEG-arm contrast; best-coverage '
                                'dual-reference stratum (fusion minus EEGNet)'})
        continue
    columns.append({'family': fam, 'kind': 'na', 'model': None, 'task': None,
                    'stats': None, 'ref_label': '', 'proto': '', 'code_sig': '',
                    'seeds': [], 'note': 'no own-EEG-arm or dual-reference paired '
                                         'contrast recorded in snapshot'})

# ---- shared row limits ----------------------------------------------------
lo_a, hi_a, hi_b, lo_c, hi_c = np.inf, -np.inf, 0.0, np.inf, -np.inf
for col in columns:
    s = col['stats']
    if s is None:
        continue
    rv = np.array(list(s['reference_summary']['subject_values'].values())) * 100
    cv = np.array(list(s['candidate_summary']['subject_values'].values())) * 100
    span_a = np.concatenate([rv, cv,
                             np.array(s['reference_summary']['bootstrap95_ci']) * 100,
                             np.array(s['candidate_summary']['bootstrap95_ci']) * 100])
    lo_a, hi_a = min(lo_a, span_a.min()), max(hi_a, span_a.max())
    hi_b = max(hi_b,
               100 * s['reference_constant_jobs'] / s['matched_job_pairs'],
               100 * s['candidate_constant_jobs'] / s['matched_job_pairs'])
    dv = np.array(list(s['subject_values'].values())) * 100
    lo_c = min(lo_c, dv.min(), 100 * s['bootstrap95_ci'][0])
    hi_c = max(hi_c, dv.max(), 100 * s['bootstrap95_ci'][1])
lo_a, hi_a = np.floor((lo_a - 3) / 5) * 5, np.ceil((hi_a + 3) / 5) * 5
hi_b = np.ceil((hi_b + 3) / 10) * 10
lo_c, hi_c = np.floor((lo_c - 2) / 5) * 5, np.ceil((hi_c + 2) / 5) * 5

# ---- figure ----------------------------------------------------------------
# drop families with no usable contrast at all (documented in the footnote)
columns = [c for c in columns if c['stats'] is not None]
ncols = len(columns)
fig, axes = plt.subplots(3, ncols, figsize=(2.55 * ncols + 0.9, 5.5),
                        sharey='row')
fig.subplots_adjust(left=.095, right=.98, bottom=.115, top=.855,
                    wspace=.24, hspace=.55)

rng = np.random.default_rng(20261008)

for ci, col in enumerate(columns):
    ax_a, ax_b, ax_c = axes[0][ci], axes[1][ci], axes[2][ci]
    s = col['stats']

    if s is None:  # n/a column: one clean message per panel
        for ax in (ax_a, ax_b, ax_c):
            ax.text(.5, .5, 'n/a', transform=ax.transAxes, ha='center',
                    va='center', fontsize=10, color=GREY)
            ax.set_xticks([])
            ax.tick_params(axis='y', left=False)
            decorate(ax)
        ax_a.set_ylim(lo_a, hi_a); ax_b.set_ylim(0, hi_b)
        ax_c.set_ylim(lo_c, hi_c)
        ax_c.axhline(0, color=GREY, lw=.9)
        continue

    # (a) performance: per-participant paired slope chart + cohort mean
    ref_map = s['reference_summary']['subject_values']
    cand_map = s['candidate_summary']['subject_values']
    subs = sorted(set(ref_map) & set(cand_map))
    rv = np.array([ref_map[k] for k in subs]) * 100
    cv = np.array([cand_map[k] for k in subs]) * 100
    for r_, c_ in zip(rv, cv):
        up = c_ >= r_
        ax_a.plot([0, 1], [r_, c_], color=NAVY if up else GREY,
                  alpha=.30 if up else .55, lw=.55, zorder=2)
    ax_a.scatter(np.zeros(len(rv)), rv, s=10, facecolor=LIGHT,
                 edgecolor=NAVY, linewidths=.4, alpha=.85, zorder=3)
    ax_a.scatter(np.ones(len(cv)), cv, s=10, facecolor=NAVY,
                 edgecolor=NAVY, linewidths=.4, alpha=.80, zorder=3)
    means = [s['reference_summary']['mean'] * 100,
             s['candidate_summary']['mean'] * 100]
    cis = [np.array(s['reference_summary']['bootstrap95_ci']) * 100,
           np.array(s['candidate_summary']['bootstrap95_ci']) * 100]
    ax_a.plot([0, 1], means, color=NAVY, lw=1.7, zorder=4,
              marker='o', ms=5.5, markeredgecolor='white',
              markeredgewidth=.7)
    for i, (mean, cint) in enumerate(zip(means, cis)):
        ax_a.errorbar(i, mean, yerr=[[mean - cint[0]], [cint[1] - mean]],
                      fmt='none', ecolor=NAVY, elinewidth=.9, capsize=3,
                      zorder=4)
    ax_a.text(-.07, means[0], f'{means[0]:.1f}', ha='right', va='center',
              fontsize=7.5, color='#444444')
    ax_a.text(1.07, means[1], f'{means[1]:.1f}', ha='left', va='center',
              fontsize=7.5, color=NAVY, fontweight='bold')
    ax_a.set_xlim(-.5, 1.5)
    ax_a.set_ylim(lo_a, hi_a)
    ax_a.set_xticks([0, 1], [col['ref_label'], 'Fusion'])

    # (b) output behavior: constant-prediction job fractions (lollipops)
    rates = [100 * s['reference_constant_jobs'] / s['matched_job_pairs'],
             100 * s['candidate_constant_jobs'] / s['matched_job_pairs']]
    for i, (v, c) in enumerate(zip(rates, [LIGHT, NAVY])):
        ax_b.vlines(i, 0, v, color=c, lw=1.6, zorder=2)
        ax_b.plot(i, v, 'o', ms=8, mfc=c, mec=NAVY, mew=.8, zorder=3)
        ax_b.text(i, v + .055 * hi_b, f'{v:.1f}', ha='center', fontsize=7.5,
                  color=NAVY if i else '#444444')
    ax_b.set_xlim(-.5, 1.5)
    ax_b.set_ylim(0, hi_b)
    ax_b.set_xticks([0, 1], [col['ref_label'], 'Fusion'])

    # (c) participant gains: delta strip + mean/CI diamond
    vals = np.array(list(s['subject_values'].values())) * 100
    jit = rng.uniform(-.15, .15, len(vals))
    ax_c.axhline(0, color='#555555', lw=1.0, zorder=2)
    pos = vals >= 0
    ax_c.scatter(jit[pos], vals[pos], s=12, facecolor=LIGHT, edgecolor=NAVY,
                 linewidths=.45, alpha=.85, zorder=3)
    ax_c.scatter(jit[~pos], vals[~pos], s=12, facecolor='white',
                 edgecolor=GREY, linewidths=.6, alpha=.9, zorder=3)
    mean = 100 * s['mean']
    lo, hi = np.array(s['bootstrap95_ci']) * 100
    ax_c.errorbar(.45, mean, yerr=[[mean - lo], [hi - mean]], fmt='D',
                  color=NAVY, capsize=3, ms=5, lw=.9,
                  markeredgecolor='white', markeredgewidth=.6, zorder=4)
    ax_c.set_xlim(-.35, .75)
    ax_c.set_ylim(lo_c, hi_c)
    ax_c.set_xticks([0, .45], ['subjects', 'mean/CI'])
    btf = blended_transform_factory(ax_c.transData, ax_c.transAxes)
    ax_c.text(.45, .97, f"{sum(v > 0 for v in vals)}/{len(vals)} positive\n"
                        f"mean {mean:+.1f} pp",
              transform=btf, ha='center', va='top', fontsize=7)
    for ax in (ax_a, ax_b, ax_c):
        decorate(ax)

# row labels (rotated, left margin) + row y-units on first column
ROW_TAGS = ['a  Performance', 'b  Output behavior', 'c  Participant gains']
ROW_UNITS = ['macro-F1 (%)', 'constant-job rate (%)', 'fusion - ref (pp)']
for ri, (tag, unit) in enumerate(zip(ROW_TAGS, ROW_UNITS)):
    pos = axes[ri][0].get_position()
    fig.text(.013, (pos.y0 + pos.y1) / 2, tag, rotation=90, ha='center',
             va='center', fontweight='bold', fontsize=9)
    axes[ri][0].set_ylabel(unit)

# column headers: dataset family + model/task + contrast tag
for ci, col in enumerate(columns):
    pos = axes[0][ci].get_position()
    cx = (pos.x0 + pos.x1) / 2
    fig.text(cx, .965, FAMILY_LABEL[col['family']], ha='center', va='center',
             fontweight='bold', fontsize=10.5)
    if col['stats'] is not None:
        n = col['stats']['subjects']
        pairs = col['stats']['matched_job_pairs']
        contrast = ('fusion vs own EEG arm' if col['kind'] == 'own'
                    else 'fusion vs EEGNet (dual-ref*)')
        fig.text(cx, .935, f"{disp(col['model'])} · {col['task']} · n={n}",
                 ha='center', va='center', fontsize=8)
        fig.text(cx, .907, f"{col['proto']} · {contrast} · {pairs} job pairs",
                 ha='center', va='center', fontsize=6.8, color=GREY)
    else:
        fig.text(cx, .935, 'no paired contrast', ha='center', va='center',
                 fontsize=8, color=GREY)

fig.text(.5, .018,
         '* hefmi: dual-reference contrast vs EEGNet (no own-EEG arm).   '
         'ds007554 omitted: no paired contrast. '
         'Intervals: exploratory participant-bootstrap 95% (5,000 resamples); '
         'grey = fusion scored lower.',
         ha='center', va='bottom', fontsize=6.8, color=GREY, linespacing=1.5)

args.out.mkdir(parents=True, exist_ok=True)
paths = []
for suffix in ['pdf', 'svg', 'png']:
    path = args.out / (args.stem + '.' + suffix)
    fig.savefig(path, dpi=300, facecolor='white')
    paths.append(path)
plt.close(fig)

# ---- printed report ---------------------------------------------------------
print(f"snapshot: {data['snapshot_time']}")
print('fig05 reliability panels - column selection (coverage-first, ties by '
      'fixed preference order; never by effect size)')
for col in columns:
    fam = col['family']
    if col['stats'] is None:
        print(f"  {fam:<10} n/a - {col['note']}")
        continue
    s = col['stats']
    vals = np.array(list(s['subject_values'].values())) * 100
    kind = 'own-EEG-arm' if col['kind'] == 'own' else 'dual-ref vs EEGNet'
    print(f"  {fam:<10} {kind} | {col['model']} / {col['task']} | {col['proto']} | "
          f"code {col['code_sig']} | seeds {','.join(str(x) for x in col['seeds'])}")
    print(f"             participants n={s['subjects']} | matched job pairs "
          f"{s['matched_job_pairs']} | positive deltas {sum(v > 0 for v in vals)}/{len(vals)}")
    print(f"             ref ({col['ref_label']}) mean macro-F1 "
          f"{100 * s['reference_summary']['mean']:.2f}% | fusion "
          f"{100 * s['candidate_summary']['mean']:.2f}% | delta "
          f"{100 * s['mean']:+.2f} pp CI[{100 * s['bootstrap95_ci'][0]:+.2f},"
          f"{100 * s['bootstrap95_ci'][1]:+.2f}]")
    print(f"             constant jobs ref/cand: {s['reference_constant_jobs']}/"
          f"{s['candidate_constant_jobs']} of {s['matched_job_pairs']}"
          + (f" | NOTE: {col['note']}" if col['kind'] == 'dual' else ''))
print('wrote: ' + ', '.join(p.name for p in paths) + f" -> {args.out}")
