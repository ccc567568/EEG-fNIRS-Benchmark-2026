"""fig18_subject_dist: per-subject macro-F1 under P2, per candidate.

STA-Net/CAAL-style subject-wise distribution: one box+strip per candidate,
pooled over that candidate's P2 tasks (each point = subject mean within a task).
Sorted by median. Exposes inter-subject spread that stratum means hide.

Data: result_rows.jsonl via analysis_common (admission+dedup).
Output: figures/fig18_subject_dist.{pdf,svg,png}
"""
import sys, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
SNAP = ROOT/"data/snapshots/20261109"
sys.path.insert(0, str(SNAP))
from analysis_common import load_rows, protocol, model, modality, subject  # noqa: E402
sys.path.insert(1, str(ROOT/"scripts"))
from model_names import disp                                               # noqa: E402

OUT = ROOT/"figures"
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':7.4,'ytick.labelsize':8,
 'axes.unicode_minus':False,'savefig.facecolor':'white'})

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
def shade(c, f=0.62):            # darker variant for edges/medians
    return (c[0]*f, c[1]*f, c[2]*f, 1.0)

subj=defaultdict(lambda: defaultdict(list))
for r in load_rows():
    if protocol(r)!='P2' or modality(r)!='multimodal': continue
    f=r.get('test_macro_f1')
    if isinstance(f,(int,float)) and math.isfinite(f):
        subj[model(r)][(r.get('task'),subject(r))].append(f)

vals={m:[np.mean(v) for v in dd.values()] for m,dd in subj.items()}
models=[m for m in vals if len(vals[m])>=8]
models.sort(key=lambda m:-np.median(vals[m]))

fig,ax=plt.subplots(figsize=(7.6,4.4))
rng=np.random.default_rng(20261011)
allv=[]
for i,m in enumerate(models):
    v=np.array(vals[m]); allv.append(v)
    x=rng.normal(i+1,0.07,size=len(v))
    ax.scatter(x,v,s=7,color=mcol(m),alpha=.5,linewidths=0,zorder=2)
bp=ax.boxplot(allv,positions=range(1,len(models)+1),widths=0.55,showfliers=False,
              patch_artist=True)
for i,(m,box) in enumerate(zip(models,bp['boxes'])):
    c=mcol(m); dc=shade(c)
    box.set(facecolor=(c[0],c[1],c[2],0.55),edgecolor=dc,lw=1.0)
    for k in (2*i,2*i+1):
        bp['whiskers'][k].set(color=dc,lw=.9)
        bp['caps'][k].set(color=dc,lw=.9)
    bp['medians'][i].set(color=shade(c,0.42),lw=1.7)
ax.axhline(0.5,color='#6b7280',ls='--',lw=1.3,zorder=1)
ax.text(0.995,0.512,'chance',transform=ax.get_yaxis_transform(),ha='right',
        va='bottom',fontsize=6.8,color='#5b6470',style='italic',
        bbox=dict(fc='white',ec='none',pad=.3),zorder=3)
ax.set_xticks(range(1,len(models)+1))
ax.set_xticklabels([f'{disp(m)} ({len(vals[m])})' for m in models],
                   rotation=40,ha='right',rotation_mode='anchor')
ax.set_ylabel('subject-mean macro-F1 (P2)')
ax.set_xlabel('candidate (sorted by median; n = subject×task means)')
ax.set_xlim(0.35,len(models)+0.65)
ax.set_ylim(0.0,1.0)
ax.set_title('Per-subject P2 macro-F1 per candidate',
             loc='left',fontsize=9.5)
ax.grid(axis='y',color='#eef1f4',lw=.7); ax.set_axisbelow(True)
for sp in ('top','right'): ax.spines[sp].set_visible(False)
fig.subplots_adjust(left=0.085,right=0.985,top=0.90,bottom=0.27)
for ext in ('pdf','svg','png'):
    fig.savefig(OUT/f'fig18_subject_dist.{ext}',dpi=300)
print('saved fig18_subject_dist; models:',len(models))
