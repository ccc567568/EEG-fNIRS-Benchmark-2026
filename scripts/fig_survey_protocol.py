"""Literature-survey figure: surveyed EEG-fNIRS papers ordered by publication
year (x-axis), y = the paper's OWN reported accuracy/F1 on its own dataset,
color = evaluation-protocol tier (P1 window-mixed / P1t trial-grouped /
P2 session-held-out / P3 LOSO). Same-paper dual-protocol numbers are connected
by dashed cliff lines.

Labels are placed in two edge columns (left/right) -- one row per label, no
vertical overlap -- with thin grey elbow leaders back to each point (straight
segment when the label sits at the point's height). Placement is a greedy
collision search adapted from the fig22 panel-(a) placer in
scripts/fig_efficiency.py: per-label candidates are scored for label-box
overlap, leader-leader crossing/proximity, and crossing foreign points; the
best layout over many random label orders is then repaired greedily.

Data: D:/paper/fusion/_protocol_audit.md + per-paper PDF text extraction
(FGANet/EFDFNet numbers cross-checked against MSTFDN's comparison Table 1 and
each source PDF). Numbers are the papers' own reported values on THEIR OWN
datasets/tasks -- not comparable across rows. No benchmark rows are used.
"""
import sys, math, random
sys.path.insert(0, r"C:/Users/LiHaoYang/AppData/Local/uv/cache/archive-v0/5XzWdgvTSOfenPDL")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path
from collections import defaultdict

OUT = Path(r"D:/EEG-fNIRS/figures") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS/figures")
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,
 'legend.fontsize':8,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})

C={'P1':'#1B3D6E','P1t':'#2A8C8C','P2':'#3A8B3A','P3':'#D55E00'}
RED='#C0352B'; GREY='#777777'
LEAD='#aab4c4'          # leader-line grey (as fig22a)
LABFS=5.0               # label fontsize (pt)

# (year, name, value, tier, kind)
#   kind: acc | f1 | mismatch (claim/protocol) | eda (non-EEG modality pair)
PTS=[
 (2018,"Chiarelli'18",    83.28,'P1t','acc'),
 (2020,'fNIRS-DCNN',      85.66,'P1', 'acc'),
 (2022,'FGANet',          85.28,'P1', 'acc'),   # mean of MI 78.59 / MA 91.96
 (2022,'HE-M2NN',         82.11,'P1', 'acc'),
 (2022,'HE-M2NN',         62.26,'P3', 'acc'),
 (2023,"Xu'23",           96.90,'P1', 'acc'),
 (2023,'CorrFilt',        94.77,'P1', 'acc'),
 (2024,'EF-Net',          99.36,'P1', 'f1'),
 (2024,'EF-Net',          65.05,'P3', 'f1'),
 (2024,"Guo'24",          88.33,'P1t','acc'),
 (2024,'GCN-CA-CapsNet',  97.91,'P1', 'acc'),
 (2024,'TAFN',            98.00,'P3', 'mismatch'),  # pooled-trial, not true LOSO
 (2025,'STA-Net',         77.94,'P2', 'acc'),   # mean 69.65/85.14/79.03
 (2025,'TSFNet',          79.19,'P2', 'acc'),   # mean 70.18/86.26/81.13
 (2025,'DeepSyncNet',     98.90,'P1', 'acc'),
 (2025,'ECA-Fusion',   83.33,'P1', 'acc'),
 (2025,'ECA-Fusion',   71.52,'P3', 'acc'),
 (2025,'EFDFNet',         84.60,'P1t','acc'),
 (2025,'EFDFNet',         72.43,'P3', 'acc'),
 (2025,'EFMLNet',         71.52,'P3', 'acc'),
 (2025,'ASAC-Net',        80.52,'P3', 'acc'),
 (2025,'MBC-ATT',         98.37,'P1', 'acc'),   # mean NBACK 98.13 / WG 98.61
 (2025,'CMA-AutoFusion',  91.00,'P3', 'mismatch'),  # claims cross-subj, split unclear
 (2026,'MSTFDN',          96.95,'P1t','acc'),   # intra 4:1+5-fold, mean over 5 tasks
 (2026,'DBSTFN',          83.47,'P1', 'acc'),   # mean 83.33/82.09/84.99
 (2026,'CAAL',            81.51,'P1t','acc'),   # intra-subj mean; split unit unspecified
 (2026,'CAAL',            75.84,'P3', 'acc'),   # LOSO mean 68.04/83.01/76.47
 (2026,'MGFNet',          99.22,'P1t','acc'),   # within-subj held-out trials
 (2026,'GIAFormer',       90.51,'P3', 'eda'),   # EDA-fNIRS AI4Pain LOSOV
 (2026,'EF-CapsDGCN',     91.72,'P3', 'acc'),   # HYGRIP, claimed cross-subject
]
CLIFFS=[('HE-M2NN',2022),('EF-Net',2024),('ECA-Fusion',2025),
        ('EFDFNet',2025),('CAAL',2026)]

# x-position: year + deterministic jitter by index within year
per=defaultdict(list)
for p in PTS: per[p[0]].append(p)
XOFF={}
for yr,lst in per.items():
    n=len(lst); offs=np.linspace(-0.28,0.28,n) if n>1 else [0.0]
    for p,off in zip(sorted(lst,key=lambda t:-t[2]),offs): XOFF[(p[1],p[2])]=off

fig,ax=plt.subplots(figsize=(7.4,4.6))
fig.subplots_adjust(left=0.07,right=0.99,top=0.90,bottom=0.11)
ax.set_xlim(2017.5,2027.2); ax.set_ylim(49,104)
ax.set_xticks(range(2018,2027))
ax.set_ylabel('reported accuracy / F1 (%)'); ax.set_xlabel('publication year')
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.tick_params(direction='out',length=3,width=.8)
ax.grid(axis='y',ls=':',lw=.4,c='#d4d4d4'); ax.set_axisbelow(True)
ax.axhline(50,ls=':',lw=.9,color=GREY,zorder=1)
chance_txt=ax.text(2017.62,51.0,'chance (binary)',fontsize=6.0,color=GREY,
                   ha='left',va='bottom',zorder=1)

def xy(name,val):
    p=[q for q in PTS if q[1]==name and q[2]==val][0]
    return p[0]+XOFF[(name,val)], val

# cliffs: connect the two protocol points of the same paper
for name,yr in CLIFFS:
    qs=[q for q in PTS if q[1]==name]
    qs.sort(key=lambda q:q[3])   # P1..P3 order
    (x1,y1),(x2,y2)=xy(qs[0][1],qs[0][2]),xy(qs[1][1],qs[1][2])
    ax.plot([x1,x2],[y1,y2],color='#B07020',lw=1.0,ls='--',zorder=1)

# scatter points; record per-point style for the labeler
REC=[]
for yr,name,val,tier,kind in PTS:
    x=yr+XOFF[(name,val)]
    if kind=='mismatch':
        ax.plot(x,val,marker='o',ms=5.2,mfc='white',mec=RED,mew=1.0,zorder=4)
        lc,mr=RED,3.6
    elif kind=='eda':
        ax.plot(x,val,marker='s',ms=4.6,mfc=GREY,mec='black',mew=.6,zorder=4)
        lc,mr='#555555',3.2
    elif kind=='f1':
        ax.plot(x,val,marker='^',ms=5.2,mfc=C[tier],mec='black',mew=.6,zorder=4)
        lc,mr=C[tier],3.6
    else:
        ax.plot(x,val,marker='o',ms=4.6,mfc=C[tier],mec='black',mew=.6,zorder=4)
        lc,mr=C[tier],3.2
    REC.append(dict(x=x,y=val,name=name,color=lc,stop=mr+4.0))

# ---------- edge-column label placer (adapted from fig_efficiency.py) --------
# Hard constraints: no label-label, label-leader, or leader-leader overlap.
# All geometry below is in display pixels as flat float tuples (x1,y1,x2,y2)
# for speed -- the original numpy version is too slow at 30 labels.
fig.canvas.draw()                        # make transData valid
tr=ax.transData; itr=tr.inverted()
def D(x,y):  return tuple(np.asarray(tr.transform((x,y)),dtype=float))
def I(px,py):return itr.transform((px,py))
PD={i:D(r['x'],r['y']) for i,r in enumerate(REC)}   # point px coords
_r=fig.canvas.get_renderer()
TW={}
def tsize(s):
    if s not in TW:
        t=ax.text(0,0,s,fontsize=LABFS,fontweight='bold')
        b=t.get_window_extent(renderer=_r); t.remove()
        TW[s]=(b.width,b.height)
    return TW[s]
for r in REC: tsize(r['name'])

def seg_int(s,t):                        # strict segment intersection
    ax,ay,bx,by=s; cx,cy,dx,dy=t
    o1=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
    o2=(bx-ax)*(dy-ay)-(by-ay)*(dx-ax)
    o3=(dx-cx)*(ay-cy)-(dy-cy)*(ax-cx)
    o4=(dx-cx)*(by-cy)-(dy-cy)*(bx-cx)
    return (o1*o2<0) and (o3*o4<0)
def _p2s(px,py,s):                       # point-to-segment distance
    ax,ay,bx,by=s; dx=bx-ax; dy=by-ay; dd=dx*dx+dy*dy
    t=0.0 if dd<1e-12 else ((px-ax)*dx+(py-ay)*dy)/dd
    if t<0.0: t=0.0
    elif t>1.0: t=1.0
    ex=ax+t*dx-px; ey=ay+t*dy-py
    return math.sqrt(ex*ex+ey*ey)
def seg_dist(s,t):                       # min distance between two segments
    if seg_int(s,t): return 0.0
    return min(_p2s(s[0],s[1],t),_p2s(s[2],s[3],t),
              _p2s(t[0],t[1],s),_p2s(t[2],t[3],s))
def seg_rect(s,r):                       # segment vs rect(x0,y0,x1,y1)
    ax,ay,bx,by=s; x0,y0,x1,y1=r
    if (x0<=ax<=x1 and y0<=ay<=y1) or (x0<=bx<=x1 and y0<=by<=y1):
        return True
    if max(ax,bx)<x0 or min(ax,bx)>x1 or max(ay,by)<y0 or min(ay,by)>y1:
        return False                                    # bbox quick reject
    return (seg_int(s,(x0,y0,x1,y0)) or seg_int(s,(x1,y0,x1,y1)) or
            seg_int(s,(x1,y1,x0,y1)) or seg_int(s,(x0,y1,x0,y0)))

axb=ax.bbox
YS=np.linspace(axb.y1-4,axb.y0+4,34)     # candidate row centres (both columns)
OBST=[tuple(chance_txt.get_window_extent(renderer=_r).extents)]
CYWIN=170.0                              # rows must stay within +-170px of point
LW=axb.width
def _sides(px):
    """points in the outer bands are pinned to their own edge column; the
    mid band (2022-2024) may use either, which lets the crowded right column
    overflow into the emptier left one."""
    if px<axb.x0+0.34*LW: return ('L',)
    if px>axb.x0+0.70*LW: return ('R',)
    return ('L','R')

def _variants(i,cx,cy):
    """leader geometry variants for label i centred at (cx,cy) px."""
    px,py=PD[i]; w,h=TW[REC[i]['name']]; stop=REC[i]['stop']
    r=(cx-w/2-1,cy-h/2-1,cx+w/2+1,cy+h/2+1)
    ex=cx-w/2-1 if cx>px else cx+w/2+1
    ux=ex-px; uy=cy-py; L=math.sqrt(ux*ux+uy*uy) or 1e-9
    sx=px+ux/L*stop; sy=py+uy/L*stop        # leader stops at dot edge
    if abs(cy-py)<6 or L<34:
        sg=((sx,sy,ex,cy),)                 # straight leader
        yield r,list(sg),[(min(sx,ex),min(sy,cy),max(sx,ex),max(sy,cy))],L
    for f in (0.3,0.55,0.8):                # elbow: diagonal, flat at label
        kx=sx+f*(ex-sx)
        sg=((sx,sy,kx,cy),(kx,cy,ex,cy))
        sb=[(min(a,c),min(b,d),max(a,c),max(b,d)) for a,b,c,d in sg]
        yield r,list(sg),sb,L
    for f in (0.72,0.9):                    # elbow: flat at point, drop at column
        kx=sx+f*(ex-sx)
        sg=((sx,sy,kx,py),(kx,py,ex,cy))
        sb=[(min(a,c),min(b,d),max(a,c),max(b,d)) for a,b,c,d in sg]
        yield r,list(sg),sb,L

def _gen(i):
    """yield (cx,cy,r,segs,sb,L) candidates: label rows on L/R edge columns."""
    px,py=PD[i]; w,h=TW[REC[i]['name']]
    for side in _sides(px):
        cx=(axb.x0+w/2+3) if side=='L' else (axb.x1-w/2-3)
        for cy in YS:
            if abs(cy-py)>CYWIN: continue
            if cy-h/2-2<axb.y0 or cy+h/2+2>axb.y1: continue
            for r,segs,sb,L in _variants(i,cx,cy):
                yield cx,cy,r,segs,sb,L

def _score(i,r,segs,sb,L,lab_rects,lead_segs,lab_rows,bound):
    px,py=PD[i]; sc=L*0.5
    cy=(r[1]+r[3])/2; cx=(r[0]+r[2])/2
    sc+=abs(cy-py)*1.2                                # prefer level rows
    if L>0.45*axb.width: sc+=8e3                      # prefer short leaders;
                                                    # a clean far slot still
                                                    # beats a colliding near one
    if r[0]-5<=px<=r[2]+5 and r[1]-5<=py<=r[3]+5:
        sc+=3e4                                       # gap to own point
    for R in OBST:                                    # fixed annotations
        if not(r[2]<R[0] or r[0]>R[2] or r[3]<R[1] or r[1]>R[3]): sc+=1e6
    if sc>bound: return sc
    for R in lab_rects:
        if not(r[2]<R[0] or r[0]>R[2] or r[3]<R[1] or r[1]>R[3]): sc+=1e6
        for k,s in enumerate(segs):
            x0,y0,x1,y1=sb[k]
            if x1<R[0] or x0>R[2] or y1<R[1]-2 or y0>R[3]+2: continue
            if seg_rect(s,R): sc+=5e4
            else:
                # leader grazing a label vertically also reads as overlap
                if seg_rect(s,(R[0],R[1]-2,R[2],R[3]+2)): sc+=8e3
        if sc>bound: return sc
    for S in lead_segs:
        for k,s in enumerate(segs):
            x0,y0,x1,y1=sb[k]
            if x1<S[1]-4 or x0>S[2]+4 or y1<S[3]-4 or y0>S[4]+4: continue
            if seg_int(s,S[0]): sc+=1e4
            else:
                dd=seg_dist(s,S[0])
                if dd<4.0: sc+=(4.0-dd)*2500          # hugging counts as overlap
        if sc>bound: return sc
    inl=cx<xmid
    for jcx,jcy,jpy in lab_rows:                      # row-order inversions tangle
        if (jcx<xmid)!=inl: continue                  # leaders -> penalise up front
        if (cy-jcy)*(py-jpy)<0 and abs(py-jpy)>1.5: sc+=2e4
    if sc>bound: return sc
    for q,(qx,qy) in PD.items():
        if q==i: continue
        if r[0]<=qx<=r[2] and r[1]<=qy<=r[3]: sc+=5e4
        for k,s in enumerate(segs):
            x0,y0,x1,y1=sb[k]
            if qx<x0-4 or qx>x1+4 or qy<y0-4 or qy>y1+4: continue
            dx=s[2]-s[0]; dy=s[3]-s[1]
            d=abs(dx*(s[1]-qy)-(s[0]-qx)*dy)/max(math.sqrt(dx*dx+dy*dy),1e-9)
            if d<4: sc+=(4-d)*600                     # leader through a foreign dot
    return sc

xmid=axb.x0+0.5*LW
def place(i,lab_rects,lead_segs,lab_rows):
    best=None; bestsc=1e18
    for cx,cy,r,segs,sb,L in _gen(i):
        sc=_score(i,r,segs,sb,L,lab_rects,lead_segs,lab_rows,bestsc)
        if sc<bestsc: bestsc,best=sc,(cx,cy,segs,r)
    return bestsc,best

def lay(order):
    lab_rects=[]; lead_segs=[]; lab_rows=[]; placed={}
    for i in order:
        sc,b=place(i,lab_rects,lead_segs,lab_rows)
        cx,cy,segs,r=b
        lab_rects.append(r); lab_rows.append((cx,cy,PD[i][1]))
        for s in segs:
            lead_segs.append((s,min(s[0],s[2]),max(s[0],s[2]),
                              min(s[1],s[3]),max(s[1],s[3])))
        placed[i]=(cx,cy,segs,r,sc)
    return sum(p[4]//1e4 for p in placed.values()),placed

orders=[sorted(PD,key=lambda i:PD[i][0]),
        sorted(PD,key=lambda i:PD[i][1],reverse=True),
        sorted(PD,key=lambda i:PD[i][1]),
        sorted(PD,key=lambda i:-PD[i][0])]
rnd=random.Random(7)
for _ in range(90):
    o=list(PD); rnd.shuffle(o); orders.append(o)
hard,placed=min((lay(o) for o in orders),key=lambda t:t[0])

def _env(ex=()):
    """rects+leaders+rows of every placed label except those in ex."""
    rr=[]; ss=[]; rows=[]
    for k,v in placed.items():
        if k in ex: continue
        rr.append(v[3]); rows.append((v[0],v[1],PD[k][1]))
        for s in v[2]:
            ss.append((s,min(s[0],s[2]),max(s[0],s[2]),min(s[1],s[3]),
                       max(s[1],s[3])))
    return rr,ss,rows
def _best_at(i,cx,cy,rr,ss,rows):
    """best variant score for label i at fixed centre (cx,cy)."""
    best=None; bestsc=1e18
    for r,segs,sb,L in _variants(i,cx,cy):
        sc=_score(i,r,segs,sb,L,rr,ss,rows,bestsc)
        if sc<bestsc: bestsc,best=sc,(cx,cy,segs,r)
    return bestsc,best
def _ptnear(s,p,dmax=3.0):
    """true if point p lies within dmax px of the segment span."""
    ax,ay,bx,by=s; px,py=p
    if px<min(ax,bx)-dmax or px>max(ax,bx)+dmax: return False
    if py<min(ay,by)-dmax or py>max(ay,by)+dmax: return False
    dx=bx-ax; dy=by-ay; dd=max(dx*dx+dy*dy,1e-9)
    if not(0<((px-ax)*dx+(py-ay)*dy)/dd<1): return False
    return abs(dx*(ay-py)-(ax-px)*dy)/math.sqrt(dd)<dmax
def _conflict(i,j):
    """any geometric conflict between placed labels i,j in the same column."""
    cxi,cyi,segsi,ri,sci=placed[i]; cxj,cyj,segsj,rj,scj=placed[j]
    if (cxi<xmid)!=(cxj<xmid): return False
    if any(seg_int(s,t) for s in segsi for t in segsj): return True
    if any(seg_dist(s,t)<3 for s in segsi for t in segsj): return True
    if any(_ptnear(s,PD[j]) for s in segsi): return True
    if any(_ptnear(t,PD[i]) for t in segsj): return True
    return False

def _swap_pass():
    """same-column row-swap descent: uncross leaders by exchanging rows."""
    for _ in range(200):
        items=list(placed.items()); improved=False
        for a in range(len(items)):
            i,(cxi,cyi,segsi,ri,sci)=items[a]
            for b in range(a+1,len(items)):
                j,(cxj,cyj,segsj,rj,scj)=items[b]
                if not _conflict(i,j): continue
                rr,ss,rows=_env([i,j])
                nsci,bi=_best_at(i,cxi,cyj,rr,ss,rows+[(cxj,cyi,PD[j][1])])
                nscj,bj=_best_at(j,cxj,cyi,rr,ss,rows+[(cxi,cyj,PD[i][1])])
                if bi is None or bj is None: continue
                if any(seg_int(s,t) for s in bi[2] for t in bj[2]): continue
                if nsci+nscj<sci+scj:
                    placed[i]=bi+(nsci,); placed[j]=bj+(nscj,)
                    improved=True; break
            if improved: break
        if not improved: break

for _round in range(4):
    # repair pass: un-place the worst offender, re-place against the remainder
    for _ in range(80):
        worst=max(placed.items(),key=lambda kv:kv[1][4])
        if worst[1][4]<1e4: break
        i=worst[0]; old=placed.pop(i)
        rr,ss,rows=_env([i])
        sc,b=place(i,rr,ss,rows)
        if sc>old[4]: placed[i]=old; continue
        cx,cy,segs,r=b; placed[i]=(cx,cy,segs,r,sc)
    _swap_pass()
    # polish: coordinate-descent re-place of every label -- rows freed by
    # earlier moves get a second chance
    improved=False
    for i in list(placed):
        old=placed.pop(i)
        rr,ss,rows=_env([i])
        sc,b=place(i,rr,ss,rows)
        if sc<old[4]-1:
            cx,cy,segs,r=b; placed[i]=(cx,cy,segs,r,sc); improved=True
        else:
            placed[i]=old
    _swap_pass()
    if not improved: break

hard=sum(p[4]//1e4 for p in placed.values())
print('hard collisions (score-based):',hard)
# real-geometry audit of the final layout
items=list(placed.items())
n_lab=n_x= n_linlab=n_labpt=n_leadpt=0
for a,(i,(cxi,cyi,segsi,ri,sci)) in enumerate(items):
    for j,(cxj,cyj,segsj,rj,scj) in items[a+1:]:
        if not(ri[2]<rj[0] or ri[0]>rj[2] or ri[3]<rj[1] or ri[1]>rj[3]):
            n_lab+=1; print('   label-label:',REC[i]['name'],REC[j]['name'])
        if any(seg_int(s,t) for s in segsi for t in segsj):
            n_x+=1; print('   leader-x-leader:',REC[i]['name'],REC[j]['name'])
        for s in segsi:
            if seg_rect(s,rj):
                n_linlab+=1; print('   leader-in-label:',REC[i]['name'],'->',REC[j]['name'])
    for q,(qx,qy) in PD.items():
        if q==i: continue
        if ri[0]<=qx<=ri[2] and ri[1]<=qy<=ri[3]:
            n_labpt+=1; print('   label-on-point:',REC[i]['name'],'covers',REC[q]['name'])
        for s in segsi:
            dx=s[2]-s[0]; dy=s[3]-s[1]
            d=abs(dx*(s[1]-qy)-(s[0]-qx)*dy)/max(math.sqrt(dx*dx+dy*dy),1e-9)
            # only count if the closest point is within the segment span
            t=((qx-s[0])*dx+(qy-s[1])*dy)/max(dx*dx+dy*dy,1e-9)
            if d<2.5 and 0<t<1:
                n_leadpt+=1; print('   leader-thru-point:',REC[i]['name'],'->',REC[q]['name'])
print(f'audit: label-label={n_lab} leaderXleader={n_x} '
      f'leader-in-label={n_linlab} label-on-pt={n_labpt} leader-thru-pt={n_leadpt}')

for i,(cx,cy,segs,r,sc) in placed.items():
    verts=[I(*s[:2]) for s in segs]+[I(*segs[-1][2:])]
    ax.plot([v[0] for v in verts],[v[1] for v in verts],color=LEAD,lw=.42,
            zorder=2.5,solid_joinstyle='miter')
    xd,yd=I(cx,cy)
    ax.text(xd,yd,REC[i]['name'],fontsize=LABFS,color=REC[i]['color'],
            ha='center',va='center',fontweight='bold',zorder=4.5,
            bbox=dict(fc='white',ec='none',pad=0.15))

leg=[Line2D([],[],marker='o',color='w',mfc=C[t],mec='black',ms=4.6,label=t)
     for t in ('P1','P1t','P2','P3')]
leg+=[Line2D([],[],color='#B07020',lw=1.0,ls='--',label='same paper, 2nd protocol'),
      Line2D([],[],marker='^',color='w',mfc='#888888',mec='black',ms=5,
             label='F1 score (not acc.)'),
      Line2D([],[],marker='o',color='w',mfc='white',mec=RED,ms=5,mew=1.0,
             label='claim/protocol mismatch'),
      Line2D([],[],marker='s',color='w',mfc=GREY,mec='black',ms=4.6,
             label='EDA–fNIRS (non-EEG pair)')]
fig.legend(handles=leg,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=4,
           frameon=False,fontsize=6.5,handletextpad=.4,columnspacing=1.0,
           handlelength=1.4)

for suf in ('pdf','svg','png'):
    fig.savefig(OUT/f'fig08_survey_protocol.{suf}',dpi=300,facecolor='white',
                bbox_inches='tight')
plt.close(fig)
print('saved fig08_survey_protocol.{pdf,svg,png}')
