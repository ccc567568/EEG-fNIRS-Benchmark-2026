"""Cost/efficiency vs honest performance -- Arena-Table-3-style attributes figure.

Panels: (a) parameter count vs P2 macro-F1; (b) median epochs-to-best vs P2;
(c) task-normalized throughput vs P2. All three x-axes are model attributes;
y is the snapshot rows-weighted P2 macro-F1 (same aggregation as fig13).

Sources: bench/runs.jsonl (n_params, stage1_best_epoch) and bench/logs/*.log
(per-epoch samples_per_s). Throughput is normalised within task (divide by the
task median across candidates) then geometric-mean-averaged across tasks, so
window-length differences do not dominate; hardware mix across jobs is not
controlled for (descriptive).
"""
import sys, csv, json, math, re, glob, random, statistics
sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
BENCH = Path(r"D:/STA-Net/bench") if Path(r"D:/STA-Net/bench").exists() else Path("/mnt/d/STA-Net/bench")
sys.path.insert(0, str(ROOT/"scripts"))
from model_names import disp
OUT = ROOT/"figures"
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})

# canonical 19 multimodal candidates (internal ids as stored in runs/strata)
CANDS = ['early_concat','late_vote','attn_fusion','cross_attn_v2','dbstfn_v2',
         'tsfnet_v2','asac_net','efnet_v2','efmlnet','he_m2nn','sta_net_v2',
         'tsmmf_v2','efdfnet_v2','tafn','caal_v2','mstfdn_v2',
         'eca_fusion_v2','deepsync_v2']
CANON = {'cross_attn':'cross_attn_v2','caal':'caal_v2','mstfdn':'mstfdn_v2',
         'eca_fusion':'eca_fusion_v2','tsmmf':'tsmmf_v2','efnet':'efnet_v2',
         'deepsync':'deepsync_v2','sta_net':'sta_net_v2','efdfnet':'efdfnet_v2',
         'dygfn':'dygfn_v2','dbstfn':'dbstfn_v2','tsfnet':'tsfnet_v2',
         'cross_attn_v2':'cross_attn_v2'}

TASKS = {'MA','MI','WG','NBACK','DSR','DS7_NBACK','DS7_NBMA','DS7_FULL',
         'DS7V2_NBACK','DS7V2_NBMA','DS7V2_FULL','HEFMI_N','HEFMI_P'}
PROTO_RE = re.compile(r'_(P1t?|P2|P3|E2|E4)_s\d+(?:_[a-z]\d+)*_\d+\.log$')

# ---------- P2 macro-F1 (rows-weighted, multimodal strata) -------------------
strata=list(csv.DictReader(open(ROOT/'analysis/stratum_inventory.csv',encoding='utf-8')))
p2={}
for m in CANDS:
    ws=[(float(r['rows']),float(r['mean_macro_f1'])) for r in strata
        if r['model']==m and r['protocol']=='P2' and r['modality']=='multimodal'
        and r['mean_macro_f1'] not in ('','None')]
    p2[m]=sum(w*f for w,f in ws)/sum(w for w,_ in ws) if ws else float('nan')

# ---------- params / epochs-to-best from snapshot result_rows ----------------
par={}; bep={}
buf_par={m:[] for m in CANDS}; buf_ep={m:[] for m in CANDS}
SNAP=ROOT/'data/snapshots/20261109/result_rows.jsonl'
seen=set()
for ln in open(SNAP,encoding='utf-8',errors='replace'):
    try: r=json.loads(ln)
    except: continue
    t=r.get('teacher','')
    m=CANON.get(t,t)
    if m not in buf_par: continue
    if r.get('eeg_only'): continue
    key=(m,r.get('task'),r.get('protocol'),r.get('seed'),r.get('job_tag'))
    if r.get('n_params'): buf_par[m].append(r['n_params']/1e6)
    if r.get('stage1_best_epoch'): buf_ep[m].append(r['stage1_best_epoch'])
for m in CANDS:
    par[m]=statistics.median(buf_par[m]) if buf_par[m] else float('nan')
    bep[m]=statistics.median(buf_ep[m]) if buf_ep[m] else float('nan')

# ---------- throughput: median samples/s per job, per (model,task) ----------
random.seed(0)
files=sorted(glob.glob(str(BENCH/'logs/*.log')))+sorted(glob.glob(str(BENCH/'logs_local/*.log')))
random.shuffle(files)
cell=collections.defaultdict(list) if False else {}
cap={}
picked=[]
for f in files:
    mm=PROTO_RE.search(f)
    if not mm: continue
    import os
    head=os.path.basename(f)
    head=head[:head.rfind('_'+mm.group(1)+'_s')]
    task=None; model=None
    for t in sorted(TASKS,key=len,reverse=True):
        if head.endswith('_'+t):
            task=t; model=head[:-len(t)-1]; break
    if model is None or task is None: continue
    m=CANON.get(model,model)
    if m not in CANDS: continue
    key=(m,task)
    if cap.get(key,0)>=18: continue
    cap[key]=cap.get(key,0)+1
    picked.append((f,m,task))
print('logs sampled:',len(picked))
sps={}
for f,m,t in picked:
    try: txt=open(f,encoding='utf-8',errors='replace').read()
    except: continue
    v=[float(x) for x in re.findall(r'samples_per_s=([0-9.]+)',txt)]
    if len(v)>4:
        sps.setdefault((m,t),[]).append(statistics.median(v[2:]))
# task-normalise then geometric-mean over tasks
tn={}
tasks_cov=sorted({t for _,t in sps})
tmed={}
for t in tasks_cov:
    vals=[statistics.median(sps[(m,t)]) for m in CANDS if (m,t) in sps]
    tmed[t]=statistics.median(vals) if vals else float('nan')
for m in CANDS:
    rel=[statistics.median(sps[(m,t)])/tmed[t] for t in tasks_cov if (m,t) in sps]
    tn[m]=math.exp(sum(math.log(x) for x in rel)/len(rel)) if rel else float('nan')
    print(f'{disp(m):<12} par={par[m]:8.2f}M ep={bep[m]:5.0f} relspeed={tn[m]:6.2f} '
          f'({len(rel)} tasks) P2={p2[m]*100:5.1f}')

# ---------- figure -----------------------------------------------------------
NAVY='#16324f'
import matplotlib.cm as cm
PAL=[cm.tab20(i/20) for i in range(20)]
# dark-ish ordering: pair up light/dark alternates so neighbouring models differ
MCOL={m:PAL[(i*7)%20] for i,m in enumerate(CANDS)}

fig=plt.figure(figsize=(7.4,2.7))
gs=fig.add_gridspec(1,3,width_ratios=[1.3,1.0,1.0],
                    left=0.06,right=0.985,top=0.80,bottom=0.19,wspace=0.42)
axA=fig.add_subplot(gs[0,0]); axB=fig.add_subplot(gs[0,1]); axC=fig.add_subplot(gs[0,2])

# (a) params vs P2 scatter -- greedy collision-free labels with elbow leaders.
# Hard constraints: no label-label, label-leader, or leader-leader overlap.
ax=axA
xmin,xmax,ymin,ymax=0.012,900,37,66
ax.set_xscale('log'); ax.set_xlim(xmin,xmax); ax.set_ylim(ymin,ymax)
pts={}
for m in CANDS:
    x,y=par[m],p2[m]*100
    if math.isnan(x) or math.isnan(y): continue
    ax.scatter(x,y,s=30,fc=MCOL[m],ec='white',lw=.5,zorder=3)
    pts[m]=(x,y)

fig.canvas.draw()                        # make transData valid
tr=ax.transData; itr=tr.inverted()
def D(x,y):  return np.asarray(tr.transform((x,y)),dtype=float)
def I(px,py):return itr.transform((px,py))
PD={m:D(x,y) for m,(x,y) in pts.items()} # point px coords
fig.canvas.draw()
_r=fig.canvas.get_renderer()
def tsize(m):
    t=ax.text(0,0,disp(m),fontsize=4.6,fontweight='bold')
    b=t.get_window_extent(renderer=_r); t.remove()
    return b.width,b.height
TW={m:tsize(m) for m in pts}

def seg_int(a,b,c,d):                    # strict segment intersection
    def o(p,q,r): return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    o1,o2,o3,o4=o(a,b,c),o(a,b,d),o(c,d,a),o(c,d,b)
    return (o1*o2<0) and (o3*o4<0)
def _p2s(p,a,b):                         # point-to-segment distance
    ab=b-a; t=np.clip(np.dot(p-a,ab)/max(np.dot(ab,ab),1e-12),0,1)
    return float(np.hypot(*(p-(a+t*ab))))
def seg_dist(a,b,c,d):                   # min distance between two segments
    if seg_int(a,b,c,d): return 0.0
    return min(_p2s(a,c,d),_p2s(b,c,d),_p2s(c,a,b),_p2s(d,a,b))
def seg_rect(a,b,r):                     # segment vs rect(x0,y0,x1,y1)
    x0,y0,x1,y1=r
    if (x0<=a[0]<=x1 and y0<=a[1]<=y1) or (x0<=b[0]<=x1 and y0<=b[1]<=y1):
        return True
    e=[(np.array([x0,y0]),np.array([x1,y0])),(np.array([x1,y0]),np.array([x1,y1])),
       (np.array([x1,y1]),np.array([x0,y1])),(np.array([x0,y1]),np.array([x0,y0]))]
    return any(seg_int(a,b,p,q) for p,q in e)

axb=ax.bbox
ys16=np.linspace(axb.y1-6,axb.y0+6,16)
# per-model overrides: NOLINE = label hugs its point, drop the leader;
# STRAIGHT = single segment, no elbow; PIN = (column, data-y) fixed slot.
NOLINE={'efdfnet_v2'}   # dot doubles as the label's bullet — no leader
STRAIGHT={'eca_fusion_v2','mstfdn_v2','deepsync_v2'}
NEAR=set()
# pins: ambiguous close points get split across columns / fixed clear slots
PIN={'sta_net_v2':('R',59.8),'deepsync_v2':('R',54.2),
     'efdfnet_v2':('L',50.6),'tafn':('L',51.0),'tsmmf_v2':('L',48.8),
     'efnet_v2':('R',45.5),'dbstfn_v2':('L',47.0),'mstfdn_v2':('R',42.5),
     'efmlnet':('L',64.9),'cross_attn_v2':('L',61.4)}

def _gen(m):
    """yield (cx,cy,r,segs,L) candidates honouring PIN/STRAIGHT rules."""
    px,py=PD[m]; w,h=TW[m]; P=np.array([px,py]); pin=PIN.get(m)
    if m in NEAR:                                   # hug-the-point candidates
        for dx in (30,-30,48,-48,0,64):
            for dy in (0,16,26,38,52,-16,-26,-38,-52):
                cx,cy=px+dx,py+dy
                r=(cx-w/2-1,cy-h/2-1,cx+w/2+1,cy+h/2+1)
                if r[0]<axb.x0+1 or r[2]>axb.x1-1 or r[1]<axb.y0+1 or r[3]>axb.y1-1:
                    continue
                edge=np.array([cx-w/2-1 if cx>px else cx+w/2+1, cy])
                u=edge-P; L=float(np.hypot(*u))
                P2=P+u/max(L,1e-9)*5.0
                segs=[] if m in NOLINE else [(P2,edge)]
                yield cx,cy,r,segs,L
        if m in NOLINE: return                      # noline stays near, no columns
    ty=D(1.0,pin[1])[1] if pin else None
    for side in ('L','R'):
        if pin and side!=pin[0]: continue
        cx=(axb.x0+w/2+3) if side=='L' else (axb.x1-w/2-3)
        if m in NOLINE:                     # label hugs its own dot: text beside marker
            cx=px+w/2+6 if pin is None or pin[0]=='L' else px-w/2-6
        for cy in ys16:
                if cy-h/2-2<axb.y0 or cy+h/2+2>axb.y1: continue
                if pin and abs(cy-ty)>8: continue
                r=(cx-w/2-1,cy-h/2-1,cx+w/2+1,cy+h/2+1)
                edge=np.array([cx-w/2-1 if cx>px else cx+w/2+1, cy])
                u=edge-P; L=float(np.hypot(*u))
                P2=P+u/max(L,1e-9)*5.0                     # leader stops at dot edge
                if m in NOLINE:
                    segset=[[]]
                elif m in STRAIGHT or abs(cy-py)<6 or L<34:
                    segset=[[(P2,edge)]]
                else:
                    segset=[]
                    for f in (0.25,0.5,0.8):
                        K=np.array([P2[0]+f*(edge[0]-P2[0]),cy])
                        segset.append([(P2,K),(K,edge)])
                for segs in segset: yield cx,cy,r,segs,L

def _score(m,r,segs,L,lab_rects,lead_segs,bound,lab_meta):
    px,py=PD[m]; sc=L*0.5
    cy=(r[1]+r[3])/2; cx=(r[0]+r[2])/2
    sc+=abs(cy-py)*1.2                                     # prefer level rows
    if m in NEAR: sc+=L*0.8                                # near labels stay close
    if axb.x0+10<cx<axb.x1-10: sc+=25                      # slight pref for outer col
    if L>0.45*axb.width: sc+=5e4                            # no cross-plot leaders
    if m not in NOLINE and r[0]-5<=px<=r[2]+5 and r[1]-5<=py<=r[3]+5:
        sc+=3e4                                              # gap to own point
    if sc>bound: return sc
    for R in lab_rects:
        if not(r[2]<R[0] or r[0]>R[2] or r[3]<R[1] or r[1]>R[3]): sc+=1e6
        for s in segs:
            if seg_rect(s[0],s[1],R): sc+=5e4
            else:
                # leader grazing a label vertically also reads as overlap
                g=seg_rect(s[0],s[1],(R[0],R[1]-2,R[2],R[3]+2))
                if g: sc+=8e3
        if sc>bound: return sc
    for S in lead_segs:
        for s in segs:
            if seg_int(s[0],s[1],S[0],S[1]): sc+=1e4
            else:
                dd=seg_dist(s[0],s[1],S[0],S[1])
                if dd<4.0: sc+=(4.0-dd)*2500               # hugging counts as overlap
        if sc>bound: return sc
    for q,(qx,qy) in PD.items():
        if q==m: continue
        if r[0]<=qx<=r[2] and r[1]<=qy<=r[3]: sc+=5e4
        for s in segs:
            d=abs((s[1][0]-s[0][0])*(s[0][1]-qy)-(s[0][0]-qx)*(s[1][1]-s[0][1]))/max(math.hypot(s[1][0]-s[0][0],s[1][1]-s[0][1]),1e-9)
            if d<4: sc+=30
    return sc

def place(m,lab_rects,lead_segs,lab_meta):
    best=None; bestsc=1e18
    for cx,cy,r,segs,L in _gen(m):
        sc=_score(m,r,segs,L,lab_rects,lead_segs,bestsc,lab_meta)
        if sc<bestsc: bestsc,best=sc,(cx,cy,segs,r)
    if best is None:                                   # pin yielded nothing: retry unpinned
        pin=PIN.pop(m,None)
        for cx,cy,r,segs,L in _gen(m):
            sc=_score(m,r,segs,L,lab_rects,lead_segs,bestsc,lab_meta)
            if sc<bestsc: bestsc,best=sc,(cx,cy,segs,r)
        if pin is not None: PIN[m]=pin
    return bestsc,best

def lay(order):
    lab_rects=[]; lead_segs=[]; placed={}; lab_meta=[]
    for m in order:
        sc,b=place(m,lab_rects,lead_segs,lab_meta)
        cx,cy,segs,r=b
        lab_rects.append(r); lead_segs.extend(segs)
        lab_meta.append((cx,cy,PD[m][1])); placed[m]=(cx,cy,segs,r,sc)
    return sum(p[4]//1e4 for p in placed.values()),placed

orders=[sorted(pts,key=lambda m:pts[m][0]),
        sorted(pts,key=lambda m:pts[m][1],reverse=True)]
rnd=random.Random(7)
for _ in range(120):
    o=list(pts); rnd.shuffle(o); orders.append(o)
orders=[[m for m in o if m in NEAR]+[m for m in o if m not in NEAR] for o in orders]
hard,placed=min((lay(o) for o in orders),key=lambda t:t[0])
# repair pass: un-place the worst offender, re-place against the remainder
for _ in range(60):
    worst=max(placed.items(),key=lambda kv:kv[1][4])
    if worst[1][4]<1e4: break
    m=worst[0]; placed.pop(m)
    others=list(placed.values())
    rr=[v[3] for v in others]; ss=[s for v in others for s in v[2]]
    mm=[(v[0],v[1],PD[k][1]) for k,v in placed.items()]
    sc,b=place(m,rr,ss,mm)
    cx,cy,segs,r=b; placed[m]=(cx,cy,segs,r,sc)
hard=sum(p[4]//1e4 for p in placed.values())
print('panel-a hard collisions:',hard)
for m,(cx,cy,segs,r,sc) in sorted(placed.items()):
    xd,yd=I(cx,cy)
    print(f'  {disp(m):<12} label@({xd:7.3f},{yd:5.1f}) point@({pts[m][0]:7.3f},{pts[m][1]:5.1f}) sc={sc:.0f}')
for m,(cx,cy,segs,r,sc) in placed.items():
    if m not in NOLINE:
        xs=[pts[m][0]]+[I(*s[1])[0] for s in segs]
        ysv=[pts[m][1]]+[I(*s[1])[1] for s in segs]
        ax.plot(xs,ysv,color='#aab4c4',lw=.42,zorder=2.5,
                solid_joinstyle='miter',clip_on=False)
    ax.text(*I(cx,cy),disp(m),fontsize=4.6,color=MCOL[m],ha='center',
            va='center',fontweight='bold',zorder=4,
            bbox=dict(fc='white',ec='none',pad=0.15))
for m in NOLINE:   # re-dot over the label so the marker stays visible
    ax.scatter([pts[m][0]],[pts[m][1]],s=34,color=MCOL[m],zorder=5,
               edgecolor='white',linewidth=.6)
ax.set_xlabel('parameters (M)',fontsize=7)
ax.set_ylabel('P2 macro-F1 (%)',fontsize=7)
ax.set_title('(a)',fontsize=7.5,loc='left',pad=2)
ax.grid(axis='y',ls=':',lw=.4,c='#cccccc'); ax.set_axisbelow(True)
ax.spines[['top','right']].set_visible(False); ax.tick_params(labelsize=6,length=2)

def bars(ax,dat,tag,xlab,logbase=None):
    ok=[m for m in CANDS if not math.isnan(dat.get(m,float('nan')))]
    ok.sort(key=lambda m:dat[m])
    miss=[m for m in CANDS if m not in ok]
    for yi,m in enumerate(ok):
        v=dat[m]
        if logbase:
            ax.barh(yi,v-logbase,left=logbase,height=0.72,fc=MCOL[m],ec='none')
            tx=max(v*1.12,logbase*1.15)
        else:
            ax.barh(yi,v,height=0.72,fc=MCOL[m],ec='none')
            tx=v
        vs=f'{v:.3f}' if v<0.1 else (f'{v:.2f}' if v<10 else f'{v:.0f}')
        ax.text(tx,yi,' '+vs,va='center',fontsize=4.8,color='#333333')
    ax.set_yticks(range(len(ok)))
    ax.set_yticklabels([disp(m) for m in ok],fontsize=5.2)
    ax.set_ylim(-0.7,len(ok)-0.3)
    ax.set_title(f'({tag})',fontsize=7.5,loc='left',pad=2)
    ax.set_xlabel(xlab,fontsize=7)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(labelsize=6,length=2)
    ax.grid(axis='x',ls=':',lw=.4,c='#cccccc'); ax.set_axisbelow(True)
    if miss:
        ax.text(1.0,-0.27,'no usable logs: '+', '.join(disp(m) for m in miss),
                fontsize=4.8,color='#8a8a8a',style='italic',
                ha='right',va='top',transform=ax.transAxes,clip_on=False)

bars(axB,{m:bep[m] for m in CANDS},'b','epochs to best (median)')
axB.set_xlim(0,34)
bars(axC,{m:tn[m] for m in CANDS},'c','throughput (task-normalised, geomean)',logbase=0.003)
axC.set_xscale('log'); axC.set_xlim(0.003,5.5)
axC.set_xticks([0.01,0.05,0.2,1,5])
axC.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:g}'))
axC.get_xaxis().set_minor_locator(plt.NullLocator())

fig.suptitle('Cost attributes vs P2 macro-F1 (bar colour = candidate)',
             fontsize=8.5,y=0.955)
for ext in ('pdf','svg','png'):
    fig.savefig(OUT/f'fig22_cost_efficiency.{ext}',dpi=300,facecolor='white')
print('wrote fig22_cost_efficiency.{pdf,svg,png}')

# dump table rows for tab_cost update
with open(ROOT/'analysis/cost_attrs.csv','w',newline='',encoding='utf-8') as fh:
    w=csv.writer(fh); w.writerow(['model','params_M','epochs_med','speed_idx','p2'])
    for m in CANDS: w.writerow([m,f'{par[m]:.2f}',f'{bep[m]:.0f}',f'{tn[m]:.2f}',f'{p2[m]:.4f}'])
print('wrote analysis/cost_attrs.csv')
