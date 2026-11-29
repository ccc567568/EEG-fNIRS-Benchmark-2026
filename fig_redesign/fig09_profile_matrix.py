import sys, csv, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path('/mnt/d/EEG-fNIRS')
ANA = ROOT / 'analysis'
OUT = ROOT / 'figures'

MCOL = {'early_concat':'#1f77b4','late_vote':'#ff7f0e','attn_fusion':'#2ca02c',
        'cross_attn_v2':'#aec7e8','sta_net_v2':'#8c564b','he_m2nn':'#ffbb78',
        'efmlnet':'#bcbd22','tafn':'#c49c94'}
MODELS = ['early_concat','late_vote','attn_fusion','cross_attn_v2',
          'sta_net_v2','he_m2nn','efmlnet','tafn']
DISP = {'early_concat':'EarlyConcat','late_vote':'LateVote','attn_fusion':'AttnFusion',
        'cross_attn_v2':'CrossAttn','sta_net_v2':'STA-Net','he_m2nn':'HE-M2NN',
        'efmlnet':'EFMLNet','tafn':'TAFN'}

strata = list(csv.DictReader(open(ANA/'stratum_inventory.csv', encoding='utf-8')))
dual  = list(csv.DictReader(open(ANA/'dual_reference_effects.csv', encoding='utf-8')))
e4    = list(csv.DictReader(open(ANA/'E4_effects.csv', encoding='utf-8')))
all_tasks = {r['task'] for r in strata}

def wf(model, proto):
    ws = [(float(r['rows']), float(r['mean_macro_f1'])) for r in strata
          if r['model']==model and r['protocol']==proto and r['modality']=='multimodal'
          and r['mean_macro_f1'] not in ('','None')]
    return sum(w*f for w,f in ws)/sum(w for w,_ in ws) if ws else float('nan')
def md(model, ref):
    v = [float(r['delta_pp']) for r in dual if r['candidate']==model and r['reference']==ref]
    return sum(v)/len(v) if v else float('nan')
def e4i(model):
    v = [float(r['delta_pp']) for r in e4 if r['model']==model]
    return 1.0/(1.0+abs(sum(v)/len(v))) if v else float('nan')
def nd(model):
    ws = [(float(r['rows']), float(r['constant_rate'])) for r in strata
          if r['model']==model and r['protocol']=='P2' and r['modality']=='multimodal'
          and r['constant_rate'] not in ('','None')]
    return 1.0 - sum(w*c for w,c in ws)/sum(w for w,_ in ws) if ws else float('nan')
def cov(model):
    return len({r['task'] for r in strata if r['model']==model and r['modality']=='multimodal'})/len(all_tasks)
def ret(model):
    p1, p2 = wf(model,'P1'), wf(model,'P2')
    return p2/p1 if not (math.isnan(p1) or math.isnan(p2) or p1==0) else float('nan')

DIMS = [('P2',      lambda m: wf(m,'P2'),        '%.2f'),
        ('P3',      lambda m: wf(m,'P3'),        '%.2f'),
        ('P2/P1',   ret,                         '%.2f'),
        ('dE (pp)', lambda m: md(m,'eegnet_v2'), '%+.1f'),
        ('dN (pp)', lambda m: md(m,'fnirs_conv'),'%+.1f'),
        ('E4',      e4i,                         '%.2f'),
        ('ND',      nd,                          '%.2f'),
        ('cov',     cov,                         '%.2f')]

# assemble
V = {}
for name, fn, fmt in DIMS:
    V[name] = {m: fn(m) for m in MODELS}

fig, ax = plt.subplots(figsize=(7.4, 3.6))
nR, nC = len(MODELS), len(DIMS)
ax.set_xlim(0, nC); ax.set_ylim(0, nR+0.4)

for ci, (name, fn, fmt) in enumerate(DIMS):
    vals = [V[name][m] for m in MODELS]
    finite = [v for v in vals if not math.isnan(v)]
    lo, hi = (min(finite), max(finite)) if finite else (0, 1)
    span = (hi - lo) or 1
    for ri, m in enumerate(MODELS):
        v = V[name][m]
        y = nR - 1 - ri
        if math.isnan(v):
            ax.add_patch(plt.Rectangle((ci, y), 1, 1, fc='#f2f2f2', ec='white', lw=1.2))
            ax.text(ci+0.5, y+0.5, 'x', ha='center', va='center', fontsize=8, color='0.55')
        else:
            frac = (v - lo) / span
            # blue-white scale per column; darker = better within column
            c = plt.cm.Blues(0.25 + 0.55*frac)
            ax.add_patch(plt.Rectangle((ci, y), 1, 1, fc=c, ec='white', lw=1.2))
            ax.text(ci+0.5, y+0.5, fmt % v, ha='center', va='center', fontsize=7.2,
                    color='white' if frac > 0.55 else '0.15')
    ax.text(ci+0.5, nR+0.18, name, ha='center', va='center', fontsize=8, fontweight='bold')

for ri, m in enumerate(MODELS):
    y = nR - 1 - ri
    ax.text(-0.12, y+0.5, DISP[m], ha='right', va='center', fontsize=8,
            color=MCOL[m], fontweight='bold')

# group separators for dimension blocks
for xb, lab in [(1.0, 'performance'), (4.5, 'paired gain'), (6.5, 'reliability')]:
    pass
ax.axhline(0, color='0.4', lw=0.8)
for x in range(nC+1):
    ax.plot([x, x], [0, nR], color='0.85', lw=0.5, zorder=0)
for y in range(nR+1):
    ax.plot([0, nC], [y, y], color='0.85', lw=0.5, zorder=0)

ax.text(0, nR+0.18, '', fontsize=1)
ax.set_xticks([]); ax.set_yticks([])
for spine in ax.spines.values(): spine.set_visible(False)
ax.text(nC, -0.35, 'per-column colour scale: darker = better within column; x = not evaluated; P2/P3 macro-F1, P2/P1 retention, dE/dN paired gains, E4 pairing insensitivity, ND non-degenerate rate, cov coverage',
        ha='right', fontsize=5.8, color='0.4')
fig.tight_layout()
out = OUT / 'fig09_multidim_profiles.pdf'
fig.savefig(out, bbox_inches='tight')
print('saved', out)
