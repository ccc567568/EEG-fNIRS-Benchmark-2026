"""Multidimensional evaluation profiles -- minimal journal-style radar array.

Layout: 2x4 grid, one radar per model. Eight dimension axes:

  Performance:  P2   = macro-F1 (session-held-out)
                P3   = macro-F1 (LOSO)
                P2/P1= retention ratio (higher = less window-mixing inflation)
  Diagnostics:  dE   = paired gain vs EEG reference (pp)
                dN   = paired gain vs fNIRS reference (pp)
  Reliability:  E4   = pairing insensitivity
                ND   = non-degenerate rate (1 - P2 const rate)
                cov  = task coverage (fraction of tasks admitted)

Vertices are min-max normalised per axis across the eight models (0.10 inner
floor).  Literature panels lack the dual-reference / E4 axes: those spokes stay
empty, carry a grey mid-spoke 'x', and are listed as n/a under the panel.

Style: thin dashed grey rings + hairline spokes, one MCOL colour per model
(same tab20 assignment as fig_efficiency), upright 5 pt axis labels, bold
model name above, one summary line below.  Snapshot records, not final results.
"""
import sys, csv, math
sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import matplotlib.colors as mcl
import numpy as np
from pathlib import Path

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
sys.path.insert(0, str(ROOT/"scripts"))
from model_names import disp
OUT = ROOT/"figures"
ANA = ROOT/"analysis"
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})

# per-model colour: same tab20 assignment as fig_efficiency.py MCOL
# (PAL[(i*7)%20] over its CANDS list), copied inline.
MCOL = {'early_concat':'#1f77b4', 'late_vote':'#ff9896', 'attn_fusion':'#7f7f7f',
        'cross_attn_v2':'#aec7e8', 'sta_net_v2':'#8c564b', 'he_m2nn':'#ffbb78',
        'efmlnet':'#bcbd22', 'tafn':'#c49c94'}

MODELS=['early_concat','late_vote','attn_fusion','cross_attn_v2',
        'sta_net_v2','he_m2nn','efmlnet','tafn']

strata=list(csv.DictReader(open(ANA/'stratum_inventory.csv',encoding='utf-8')))
dual =list(csv.DictReader(open(ANA/'dual_reference_effects.csv',encoding='utf-8')))
e4   =list(csv.DictReader(open(ANA/'E4_effects.csv',encoding='utf-8')))
all_tasks={r['task'] for r in strata}

def wf(model,proto):
    ws=[(float(r['rows']),float(r['mean_macro_f1'])) for r in strata
        if r['model']==model and r['protocol']==proto and r['modality']=='multimodal'
        and r['mean_macro_f1'] not in ('','None')]
    return sum(w*f for w,f in ws)/sum(w for w,_ in ws) if ws else float('nan')
def md(model,ref):
    v=[float(r['delta_pp']) for r in dual if r['candidate']==model and r['reference']==ref]
    return sum(v)/len(v) if v else float('nan')
def e4i(model):
    v=[float(r['delta_pp']) for r in e4 if r['model']==model]
    return 1.0/(1.0+abs(sum(v)/len(v))) if v else float('nan')
def nd(model):
    ws=[(float(r['rows']),float(r['constant_rate'])) for r in strata
        if r['model']==model and r['protocol']=='P2' and r['modality']=='multimodal'
        and r['constant_rate'] not in ('','None')]
    return 1.0-sum(w*c for w,c in ws)/sum(w for w,_ in ws) if ws else float('nan')
def cov(model):
    return len({r['task'] for r in strata
                if r['model']==model and r['modality']=='multimodal'})/len(all_tasks)
def ret(model):
    p1,p2=wf(model,'P1'),wf(model,'P2')
    return p2/p1 if not (math.isnan(p1) or math.isnan(p2) or p1==0) else float('nan')

DIMS=[('P2',lambda m:wf(m,'P2')),('P3',lambda m:wf(m,'P3')),
      ('P2/P1',ret),('$\\Delta$E',lambda m:md(m,'eegnet_v2')),
      ('$\\Delta$N',lambda m:md(m,'fnirs_conv')),
      ('E4',e4i),('ND',nd),('cov',cov)]
ND_=8
# spoke angles: dim1 at 112.5 deg, clockwise 45 deg steps -> dims 1-2 straddle top
ANG=[math.radians(112.5-45*k) for k in range(ND_)]

raw={m:[f(m) for _,f in DIMS] for m in MODELS}
norm={m:[] for m in MODELS}
for j,(nm,_) in enumerate(DIMS):
    col=[raw[m][j] for m in MODELS if not math.isnan(raw[m][j])]
    lo,hi=(min(col),max(col)) if col else (0,1)
    for m in MODELS:
        v=raw[m][j]
        norm[m].append(np.nan if math.isnan(v)
                       else (0.10+0.90*(v-lo)/(hi-lo) if hi>lo else 0.5))
    print(f"{nm:>6}: "+' '.join(f"{m}={raw[m][j]:.3f}" if not math.isnan(raw[m][j])
                                else f"{m}=--" for m in MODELS))

def shade(hexc,f=0.60):
    """darken a hex colour -> legible stroke of the same hue family."""
    r,g,b=mcl.to_rgb(hexc); return (r*f,g*f,b*f)

def draw_radar(ax,model):
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_xlim(-1.56,1.56); ax.set_ylim(-1.58,1.60)
    col=MCOL[model]; edge=shade(col)
    # concentric dashed grid (3 rings) + hairline spokes
    for rr in (1/3,2/3,1.0):
        ax.add_patch(mp.Circle((0,0),rr,fill=False,ec='#c9c9c9',lw=.4,
                               ls=(0,(1.6,1.8)),zorder=1))
    for a in ANG:
        ax.plot([0,math.cos(a)],[0,math.sin(a)],color='#d6d6d6',lw=.45,zorder=1)
    # minimal scale ticks: centre 0 + ring top 1 (normalised units)
    ax.text(0.035,-0.045,'0',ha='left',va='top',fontsize=3.6,color='#9a9a9a',zorder=2)
    ax.text(0.035,1.0,'1',ha='left',va='center',fontsize=3.6,color='#9a9a9a',zorder=2)
    # upright axis labels at spoke tips
    for (nm,_),a in zip(DIMS,ANG):
        c,s=math.cos(a),math.sin(a)
        ha='left' if c>0.5 else ('right' if c<-0.5 else 'center')
        va='bottom' if s>0.5 else ('top' if s<-0.5 else 'center')
        ax.text(c*1.14,s*1.14,nm,ha=ha,va=va,fontsize=5.0,color='#333333',
                zorder=3)
    # polygon: edges only between adjacent present vertices; missing -> grey gap
    v=np.array(norm[model],dtype=float); ok=~np.isnan(v)
    pts=np.c_[np.cos(ANG)*v,np.sin(ANG)*v]
    ax.fill(pts[ok,0],pts[ok,1],fc=col,alpha=.20,lw=0,zorder=4)
    for i in range(ND_):
        i2=(i+1)%ND_
        if ok[i] and ok[i2]:
            ax.plot([pts[i,0],pts[i2,0]],[pts[i,1],pts[i2,1]],
                    color=edge,lw=1.1,zorder=5)
    for j in range(ND_):
        if ok[j]:
            ax.plot(pts[j,0],pts[j,1],marker='o',ms=2.4,mfc=edge,
                    mec='white',mew=.4,zorder=6)
        else:
            ax.plot(math.cos(ANG[j])*.55,math.sin(ANG[j])*.55,marker='x',
                    ms=3.0,color='#a6a6a6',mew=.8,zorder=6)

def summary(model):
    v=norm[model]; mx=np.nanmax(v)
    best=[DIMS[j][0] for j in range(ND_)
          if not np.isnan(v[j]) and v[j]>=mx-1e-6]   # ties within fp noise
    miss=[DIMS[j][0] for j in range(ND_) if np.isnan(v[j])]
    s=f"P2 = {raw[model][0]*100:.1f} · best {'/'.join(best)}"
    if miss: s+=f" · n/a {','.join(miss)}"
    return s

fig,axes=plt.subplots(2,4,figsize=(7.2,4.15))
fig.subplots_adjust(left=.005,right=.995,top=.94,bottom=.065,wspace=.08,hspace=.30)
for ax,m in zip(axes.ravel(),MODELS):
    draw_radar(ax,m)
    ax.text(0,1.52,disp(m),ha='center',va='center',fontsize=7.5,
            fontweight='bold',color='#1a1a1a')
    ax.text(0,-1.50,summary(m),ha='center',va='center',fontsize=4.7,
            color='#555555')
fig.text(.008,.006,'P2/P3 macro-F1 · P2/P1 retention · ΔE/ΔN gain vs EEG/fNIRS (pp) · '
                   'E4 insensitivity · ND non-degenerate · cov coverage;   '
                   'min–max normalised per axis;   × = not evaluated',
         fontsize=4.3,color='#777777',style='italic',ha='left',va='bottom')
for suf in ('pdf','svg','png'):
    fig.savefig(OUT/f'fig09_multidim_profiles.{suf}',dpi=300,facecolor='white',
                bbox_inches='tight',pad_inches=.04)
plt.close(fig)
print('saved fig09_multidim_profiles.{pdf,svg,png}')
