import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rows = list(csv.DictReader(open('/mnt/d/EEG-fNIRS/stanet_work/bench/audit_20261122/evidence/e5_lag_shift_curves.csv', encoding='utf-8')))
for r in rows:
    r['f1'] = float(r['macro_f1']); r['sh'] = float(r['shift_seconds'])

subs = sorted(set(r['subject'] for r in rows))
shifts = [-6,-4,-2,0,2,4,6]
def get(s, mod, sh):
    v = [r['f1'] for r in rows if r['subject']==s and r['modality']==mod and r['sh']==sh]
    return v[0] if v else None

fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.0), gridspec_kw={'width_ratios':[1.2,1,1]})

# ---------- (a) mean shift curves, valid folds ----------
ax = axes[0]
valid = [s for s in subs if get(s,'baseline',0) and get(s,'baseline',0) > 0.34]
colors = {'fnirs':'#b2182b', 'eeg':'#2166ac'}
for mod, lab in [('fnirs','fNIRS shift'), ('eeg','EEG shift')]:
    means = []
    for sh in shifts:
        vals = []
        for s in valid:
            if sh == 0:
                vals.append(get(s,'baseline',0))
            else:
                v = get(s,mod,sh)
                if v is not None: vals.append(v)
        means.append(np.mean(vals) if vals else np.nan)
    ax.plot(shifts, means, '-o', color=colors[mod], ms=4, lw=1.4, label=lab, zorder=3)
zero_floor = np.mean([get(s,'fnirs_zero',0) for s in valid])
base_mean = np.mean([get(s,'baseline',0) for s in valid])
ax.axhline(zero_floor, color='0.45', lw=0.9, ls=':', zorder=1)
ax.text(-5.8, zero_floor+0.006, 'fNIRS-zeroed floor', fontsize=6.3, color='0.4')
ax.axhline(base_mean, color='0.75', lw=0.8, ls='--', zorder=1)
ax.text(2.6, base_mean+0.006, 'intact baseline', fontsize=6.3, color='0.45')
ax.set_xlabel('circular shift (s)', fontsize=8)
ax.set_ylabel('macro-F1', fontsize=8)
ax.set_title('(a) shift-response curves\n(mean over valid folds)', fontsize=8, loc='left')
ax.legend(fontsize=6.6, frameon=False, loc='lower right')
ax.tick_params(labelsize=7)
ax.set_ylim(0.3, 0.56)

# ---------- (b) per-fold fNIRS-shift lines incl. collapsed ----------
axb = axes[1]
fcol = {'S01':'0.55','S02':'#1b7837','S03':'#08519c'}
for s in subs:
    ys = []
    for sh in shifts:
        ys.append(get(s,'baseline',0) if sh==0 else get(s,'fnirs',sh))
    if any(v is None for v in ys): continue
    axb.plot(shifts, ys, '-o', ms=3, lw=1.1, color=fcol[s], label=s + (' (collapsed)' if s=='S01' else ''), zorder=3)
axb.axhline(0.333, color='0.6', lw=0.8, ls=':')
axb.text(-5.8, 0.336, 'chance/constant', fontsize=6.2, color='0.45')
axb.set_xlabel('circular shift (s)', fontsize=8)
axb.set_title('(b) per-fold fNIRS shift\n(S01 = constant-output collapse)', fontsize=8, loc='left')
axb.legend(fontsize=6.4, frameon=False, loc='center right')
axb.tick_params(labelsize=7)
axb.set_ylim(0.3, 0.56)

# ---------- (c) condition bars per valid fold ----------
axc = axes[2]
conds = [('intact', lambda s: get(s,'baseline',0)),
         ('fNIRS\n+6s', lambda s: get(s,'fnirs',6)),
         ('fNIRS\nzeroed', lambda s: get(s,'fnirs_zero',0)),
         ('labels\nshuffled', lambda s: get(s,'label_shuffle',0))]
xpos = np.arange(len(conds))
w = 0.32
for i, s in enumerate(valid):
    vals = [f(s) for _, f in conds]
    axc.bar(xpos + (i - (len(valid)-1)/2)*w, vals, width=w*0.9,
            color=fcol[s], alpha=0.85, label=s, zorder=3)
axc.set_xticks(list(xpos))
axc.set_xticklabels([c for c,_ in conds], fontsize=6.8)
axc.set_ylim(0.3, 0.56)
axc.set_title('(c) control conditions\n(per valid fold)', fontsize=8, loc='left')
axc.tick_params(labelsize=7)
axc.legend(fontsize=6.4, frameon=False, loc='upper right')
axc.grid(axis='y', color='0.93', lw=0.5, zorder=0)

for a in axes:
    for spine in ('top','right'): a.spines[spine].set_visible(False)
fig.tight_layout()
out = '/mnt/d/EEG-fNIRS/figures/fig29_lag_shift.pdf'
fig.savefig(out)
print('saved', out)
