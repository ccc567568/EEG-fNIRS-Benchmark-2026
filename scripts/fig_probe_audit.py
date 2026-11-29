"""fig16_probe_audit: modality-ablation probes under P2.

Panel (a) -- "fNIRS removed":  intact macro-F1 dot connected to fnirs_zero per
candidate (fnirs_shuffle shown as a secondary grey marker).
Panel (b) -- "EEG removed":   intact dot vs fnirs_only value per candidate.

Forest-plot layout: each dumbbell panel is followed by a narrow value column
axes (aligned via shared y), so the per-row delta never sits on top of a
marker.  Both panels share ONE row order -- rows are sorted by the panel-(a)
delta (intact - fnirs_zero) descending, so row i is the same model on both
sides.  Delta = F1 points lost when the modality is removed (x10^2).

Data: data/snapshots/20261021_1200/result_rows.jsonl via analysis_common
(admission + dedup identical to the snapshot pipeline).
Output: figures/fig16_probe_audit.{pdf,svg,png}
"""
import sys, math, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
SNAP = ROOT/"data/snapshots/20261109"
sys.path.insert(0, str(SNAP))
from analysis_common import load_rows, protocol, model, modality   # noqa: E402
sys.path.insert(1, str(ROOT/"scripts"))
from model_names import disp                                       # noqa: E402

OUT = ROOT/"figures"
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,
 'axes.unicode_minus':False,'savefig.facecolor':'white'})

PROBE_KEYS = ['fnirs_shuffle','fnirs_zero','fnirs_only']

rows=[r for r in load_rows() if protocol(r)=='P2' and modality(r)=='multimodal']
agg=defaultdict(lambda: defaultdict(list))
ntask=defaultdict(set)
for r in rows:
    m=model(r); ntask[m].add(r.get('task'))
    agg[m]['intact'].append(r.get('test_macro_f1'))
    for p in PROBE_KEYS:
        v=(r.get('audit_probes') or {}).get(p) or {}
        f=v.get('macro_f1', v.get('f1'))
        if isinstance(f,(int,float)) and math.isfinite(f):
            agg[m][p].append(f)

models=[m for m in agg if agg[m]['intact']]
def mean(m,p):
    v=agg[m].get(p)
    return float(np.mean(v)) if v else None

# ONE shared row order for both panels: sort by the panel-(a) delta
# (intact - fnirs_zero) descending -> strongest fNIRS reliance on top.
def reliance(m):
    a,b=mean(m,'intact'),mean(m,'fnirs_zero')
    return (a-b) if (a is not None and b is not None) else -1
models.sort(key=reliance, reverse=True)

# layout: [row labels] axL | value col L | axR | value col R
fig=plt.figure(figsize=(8.6,5.8))
gs=fig.add_gridspec(1,4,width_ratios=[1.15,0.34,1.0,0.34],wspace=0.045)
axL=fig.add_subplot(gs[0])
colL=fig.add_subplot(gs[1],sharey=axL)
axR=fig.add_subplot(gs[2],sharey=axL)
colR=fig.add_subplot(gs[3],sharey=axL)
for cax in (colL,colR):
    cax.set_xlim(0,1); cax.axis('off')

n=len(models)
ypos={m:i for i,m in enumerate(models)}
axL.set_ylim(n-0.5,-0.5)          # inverted; shared by all four axes
C={'intact':'#16324f','zero':'#e07b39','shuf':'#9aa7b4','fn':'#3a7d5c'}

# zebra stripes across panels AND value columns -> row tracking left-to-right
for ax in (axL,axR):
    for i in range(0,n,2):
        ax.axhspan(i-0.5,i+0.5,fc='#f4f7fa',lw=0,zorder=0)
# value columns read as one continuous table band
for cax in (colL,colR):
    cax.axhspan(-0.5,n-0.5,fc='#eef2f6',lw=0,zorder=0)

for m in models:
    y=ypos[m]; a=mean(m,'intact')
    s=mean(m,'fnirs_shuffle'); z=mean(m,'fnirs_zero'); fo=mean(m,'fnirs_only')
    if z is not None:
        axL.plot([z,a],[y,y],color=C['zero'],lw=1.6,alpha=.55,zorder=1)
        axL.scatter([z],[y],marker='o',s=26,color='white',edgecolor=C['zero'],lw=1.4,zorder=3)
    if s is not None:
        axL.scatter([s],[y],marker='o',s=22,color='white',edgecolor=C['shuf'],lw=1.2,zorder=2)
    axL.scatter([a],[y],marker='o',s=30,color=C['intact'],zorder=4)
    # panel-(a) value column: F1 points lost when fNIRS is removed
    dz=a-z if z is not None else None
    colL.text(0.04,y,'--' if dz is None else f'{dz*100:+.1f}',
              va='center',ha='left',fontsize=7.2,
              color=(C['zero'] if dz>0.06 else '#8a8f96') if dz is not None else '#8a8f96')
    if fo is not None:
        axR.plot([min(fo,a),max(fo,a)],[y,y],color=C['fn'],lw=1.6,alpha=.45,zorder=1)
        axR.scatter([fo],[y],marker='D',s=22,color='white',edgecolor=C['fn'],lw=1.4,zorder=3)
    axR.scatter([a],[y],marker='o',s=30,color=C['intact'],zorder=4)
    # panel-(b) value column: F1 points lost when EEG is removed
    df=a-fo if fo is not None else None
    colR.text(0.04,y,'--' if df is None else f'{df*100:+.1f}',
              va='center',ha='left',fontsize=7.2,
              color=(C['fn'] if df<0.05 else '#8a8f96') if df is not None else '#8a8f96')

for ax,(t,sub) in zip((axL,axR),(('fNIRS removed','(a)'),('EEG removed','(b)'))):
    ax.axvline(0.5,color='#7d92a3',ls=(0,(4,2)),lw=1.6,zorder=0)  # bolded reference
    ax.set_title(f'{sub}  {t}',loc='left',fontsize=9)
    ax.grid(axis='x',color='#e6ebef',lw=.7)
    ax.set_axisbelow(True)
    for sp in ('top','right'): ax.spines[sp].set_visible(False)

# column headers sit on the panel-title baseline, hugging their own panel
for cax in (colL,colR):
    cax.set_title(r'$\Delta$F1 ($\times10^{2}$)',loc='left',fontsize=7.2,
                  color='#4a545e',pad=6.0)

axL.set_yticks([ypos[m] for m in models])
axL.set_yticklabels([f'{disp(m)} ({len(ntask[m])}t)' for m in models],fontsize=7.4)
# add_subplot(sharey=...) does NOT auto-hide tick labels -> suppress the
# duplicate row labels that would otherwise print inside the colL gutter
axR.tick_params(axis='y',left=False,labelleft=False)
axL.set_xlabel('mean macro-F1 (P2, over admitted rows)')
axR.set_xlabel('mean macro-F1')
axL.set_xlim(0.28,0.68); axR.set_xlim(0.28,0.68)

leg=[Line2D([0],[0],marker='o',color='none',markerfacecolor=C['intact'],markersize=6,label='intact'),
     Line2D([0],[0],marker='o',color='none',markerfacecolor='white',markeredgecolor=C['zero'],markersize=6,label='fNIRS zeroed'),
     Line2D([0],[0],marker='o',color='none',markerfacecolor='white',markeredgecolor=C['shuf'],markersize=6,label='fNIRS shuffled'),
     Line2D([0],[0],marker='D',color='none',markerfacecolor='white',markeredgecolor=C['fn'],markersize=6,label='fNIRS only (EEG removed)')]
fig.legend(handles=leg,loc='lower center',ncol=4,fontsize=7.6,frameon=False,
           handletextpad=0.4,columnspacing=1.2,bbox_to_anchor=(0.56,0.005))
fig.suptitle('Modality-ablation probes (P2): F1 points lost per ablation',
             fontsize=9.5,y=0.99)
fig.subplots_adjust(left=0.145,right=0.99,top=0.90,bottom=0.115)
for ext in ('pdf','svg','png'):
    fig.savefig(OUT/f'fig16_probe_audit.{ext}',dpi=300)
print('saved fig16_probe_audit.{pdf,svg,png}; models:',len(models))
PYEOF_MARKER_IGNORE = None
