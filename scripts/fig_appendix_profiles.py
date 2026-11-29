"""Appendix figure (EEG-Arena E.2.1-style): per-model score profiles across the
protocol axis P1 -> P1t -> P2 -> P3. Small multiples, one per fusion candidate,
sorted by P1-P2 inflation. Thick line = row-weighted mean macro-F1 over tasks;
dots = per-task means, COLOURED BY DATASET FAMILY so the floor-bound DS7 block
and the high-scoring A/B tasks separate visually. The translucent wedge under
the P1->P2 mean segment marks the inflation area; the corner badge reports it.
All values from analysis/stratum_inventory.csv (snapshot records, not final).
"""
import sys, csv, math
sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"D:/EEG-fNIRS")
if not (ROOT/'analysis'/'stratum_inventory.csv').exists():
    ROOT = Path("/mnt/d/EEG-fNIRS")
sys.path.insert(0, str(ROOT/"scripts"))
from model_names import disp
OUT = ROOT/"figures"
ANA = ROOT/"analysis"
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':6.5,'ytick.labelsize':6.5,
 'legend.fontsize':7,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})

PROTOS=['P1','P1t','P2','P3']

# dataset-family colours (shared with the paper's palette family)
FAM = {
 'datasetA':  ('#315E91','A: MA/MI'),
 'datasetB':  ('#00866C','B: WG/NBACK/DSR'),
 'hefmi':     ('#E08214','HEFMI'),
 'ds007554':  ('#A50F15','DS7'),
 'ds7v2':     ('#7B4FB8','DS7v2'),
}
def fam_of(task):
    if task in ('MA','MI'): return 'datasetA'
    if task in ('WG','NBACK','DSR'): return 'datasetB'
    if task.startswith('HEFMI'): return 'hefmi'
    if task.startswith('DS7V2'): return 'ds7v2'
    return 'ds007554'

rows=[r for r in csv.DictReader(open(ANA/'stratum_inventory.csv',encoding='utf-8'))
      if r['modality']=='multimodal' and r['protocol'] in PROTOS
      and r['mean_macro_f1'] not in ('','None')]

# per (model,task,proto) weighted mean f1
agg=defaultdict(lambda: defaultdict(list))
for r in rows:
    agg[(r['model'],r['task'])][r['protocol']].append((float(r['rows']),float(r['mean_macro_f1'])))

def wmean(ws):
    return sum(w*f for w,f in ws)/sum(w for w,_ in ws) if ws else float('nan')

def model_proto_mean(m,p):
    return wmean([wf for t in agg if t[0]==m for wf in agg[t][p]])

models=sorted({m for m,_ in agg})
keep=[m for m in models
      if sum(1 for p in PROTOS for t in agg if t[0]==m and agg[t][p])>=2
      and len({t for t in agg if t[0]==m})>=3]

# sort by P1->P2 inflation, largest first (narrative order, matches fig13)
def gap_of(m):
    p1,p2=model_proto_mean(m,'P1'),model_proto_mean(m,'P2')
    return (p1-p2) if not (math.isnan(p1) or math.isnan(p2)) else float('nan')
keep.sort(key=lambda m:(-gap_of(m) if not math.isnan(gap_of(m)) else 0, m))

def gap_color(g):
    if math.isnan(g): return '#888888'
    if g>=0.30: return '#A50F15'
    if g>=0.15: return '#D55E00'
    return '#777777'

fig,axes=plt.subplots(5,4,figsize=(7.4,8.8),sharex=True,sharey=True)
axes=axes.ravel()
X=np.arange(4)
rng=np.random.default_rng(7)
for k,(ax,m) in enumerate(zip(axes,keep)):
    curve=[model_proto_mean(m,p) for p in PROTOS]

    # inflation wedge: area between the P1->P2 mean segment and the P2 level
    p1,p2=curve[0],curve[2]
    g=gap_of(m)
    if not math.isnan(g) and g>0:
        ax.fill([0,2,0],[p1,p2,p2],color='#A50F15',alpha=.10,zorder=0,lw=0)

    # per-task dots jittered, coloured by dataset family
    for t in sorted(agg):
        if t[0]!=m: continue
        c,_=FAM[fam_of(t[1])]
        for i,p in enumerate(PROTOS):
            v=wmean(agg[t][p])
            if not math.isnan(v):
                ax.scatter(X[i]+rng.uniform(-.16,.16),v,s=7,color=c,
                           alpha=.50,lw=0,zorder=1)
    xs=[i for i,v in enumerate(curve) if not math.isnan(v)]
    ax.plot([X[i] for i in xs],[curve[i] for i in xs],color='#1B3D6E',
            lw=1.7,marker='o',ms=3.6,zorder=3)
    ax.axhline(.5,ls=':',lw=.6,color='#BBBBBB',zorder=0)
    ax.set_title(disp(m),fontsize=7.5)
    if not math.isnan(g):
        ax.text(.97,.94,f'$-${g*100:.0f}pp',transform=ax.transAxes,
                ha='right',va='top',fontsize=7.5,color=gap_color(g),
                fontweight='bold')
    ax.set_xlim(-.3,3.3); ax.set_ylim(.35,1.02)
    if k%4==0: ax.set_ylabel('macro-F1')
    if k>=16:
        ax.set_xticks(X); ax.set_xticklabels(PROTOS)
    else:
        ax.set_xticks(X); ax.set_xticklabels(['','','',''])
    for s in ('top','right'): ax.spines[s].set_visible(False)

# last empty panel -> dataset-family legend
for ax in axes[len(keep):]:
    ax.axis('off')
if len(axes)>len(keep):
    axl=axes[len(keep)]
    axl.axis('on'); axl.set_xticks([]); axl.set_yticks([])
    for s in axl.spines.values(): s.set_visible(False)
    hs=[Line2D([],[],marker='o',color='w',mfc=c,mec='none',ms=5,label=lab)
        for c,lab in FAM.values()]
    hs.append(Line2D([],[],color='#1B3D6E',lw=1.7,marker='o',ms=3.6,
                     label='row-weighted mean'))
    hs.append(Patch(facecolor='#A50F15',alpha=.25,
                    edgecolor='none',label='P1$\\to$P2 gap'))
    axl.legend(handles=hs,loc='center',frameon=False,fontsize=7,
               handletextpad=.5,borderaxespad=0,labelspacing=1.0,
               title='dots = per-task means',title_fontsize=7.5)

fig.suptitle('Protocol profiles per candidate, sorted by P1$\\to$P2 gap',
             fontsize=9)
fig.tight_layout(rect=[0,0,1,0.96])
for suf in ('pdf','svg','png'):
    fig.savefig(OUT/f'figA1_protocol_profiles.{suf}',dpi=300,facecolor='white',
                bbox_inches='tight')
plt.close(fig)
print(f'kept {len(keep)} models:',keep)
print('saved figA1_protocol_profiles.{pdf,svg,png}')
