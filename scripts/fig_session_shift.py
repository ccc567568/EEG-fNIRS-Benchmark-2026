"""fig19_session_shift: subject/session signatures in processed windows,
one column per dataset family (3 rows x 4 cols, compact).

Columns: datasetA/MA, datasetB/NBACK, ds007554/NBACK, hefmi/Normals.
Row 1: t-SNE (exact-gradient, perplexity 30) coloured by subject (8 shown,
       <=2000 windows, per-subject subsampled).
Row 2: t-SNE for one example subject per column, coloured by session.
       Every t-SNE panel embeds its decode stat (CAAL-style bold 'acc ='
       note); session legend is shared at figure top (no in-panel legends).
Row 3: three consolidated panels spanning all columns --
       (c) grouped bars of subject-ID vs session-ID decode vs chance;
       (d) session-pair RBF-MMD^2 (subject median, log scale, sparse ticks);
       (e) per-dataset session-pair MMD^2 matrices (subject median).

Decodable subject/session signatures = the correlation structure that P1
leaks and P2/P3 block (descriptive, not causal).

Session provenance (verified 2026-10):
  * datasetB/NBACK, ds007554/*, hefmi/* npz files store a per-window
    'session' array -- sessions are contiguous blocks; some subjects have
    <3 sessions (pairwise MMD pools subjects having both sessions;
    session decode requires >=2 sessions).
  * datasetA/MA npz has no session key: sessions assumed contiguous
    200-window blocks (n=600 = 3x200 for all 29 subjects), consistent
    with the benchmark's 3-session P2 split for this task.

Features per window (data-side, no model): EEG channel mean + log-std,
fNIRS channel mean per chromophore. Global z-score only (identity preserved).
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
DAT  = Path(r"D:/STA-Net_processed") if Path(r"D:/STA-Net_processed").exists() else Path("/mnt/d/STA-Net_processed")
OUT  = ROOT/"figures"
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
 'axes.unicode_minus':False,'savefig.facecolor':'white'})

WPS   = 200    # windows-per-session fallback when npz lacks a 'session' array
N_SUB = 8      # subjects shown in row-1 t-SNE
N_PTS = 2000   # max windows in row-1 t-SNE
SESCOL = ['#315E91','#e07b39','#3a7d5c']
SUBC, SESC = '#315E91', '#e07b39'

COLS = [
    dict(fam='datasetA',  task='MA',      tag='datasetA\nMA'),
    dict(fam='datasetB',  task='NBACK',   tag='datasetB\nN-back'),
    dict(fam='ds007554',  task='NBACK',   tag='ds007554\nN-back'),
    dict(fam='hefmi',     task='Normals', tag='hefmi\nNormals'),
]

def feats(z):
    e=z['eeg'].astype(np.float32); f=z['fnirs'].astype(np.float32)
    fe=np.concatenate([e.mean(2), np.log(e.std(2)+1e-9)],axis=1)
    ff=np.concatenate([f.mean(axis=(1,3))[:, :,0], f.mean(axis=(1,3))[:, :,1]],axis=1)
    return np.concatenate([fe,ff],axis=1)
def zg(X): return (X-X.mean(0))/(X.std(0)+1e-9)
def tsne2(X, perp=30, iters=800, seed=0):
    # exact-gradient t-SNE (van der Maaten & Hinton), sklearn-style schedule:
    # early exaggeration x12 for 250 iters, momentum 0.5->0.8, lr = max(N/48,50)
    from scipy.spatial.distance import pdist, squareform
    X=zg(X); n=len(X)
    D=squareform(pdist(X,'sqeuclidean'))
    P=np.zeros((n,n)); tgt=np.log(perp); beta=np.ones(n)
    for i in range(n):
        lo,hi=-np.inf,np.inf; Di=np.delete(D[i],i)
        for _ in range(50):
            p=np.exp(-beta[i]*Di); s=p.sum()
            if s<=0: s=1e-12
            p=p/s; H=-(p[p>0]*np.log(p[p>0])).sum(); err=H-tgt
            if abs(err)<1e-4: break
            if err>0: lo=beta[i]; beta[i]=beta[i]*2 if np.isinf(hi) else (beta[i]+hi)/2
            else: hi=beta[i]; beta[i]=beta[i]/2 if np.isinf(lo) else (beta[i]+lo)/2
        P[i,np.arange(n)!=i]=p
    P=(P+P.T)/(2*n); P=np.maximum(P,1e-12); P=P*12.0
    Y=np.random.default_rng(seed).normal(0,1e-4,(n,2))
    inc=np.zeros_like(Y); lr=max(n/48.0,50.0)
    for t in range(iters):
        W=squareform(pdist(Y,'sqeuclidean')); W=1/(1+W); np.fill_diagonal(W,0)
        L=(P-W/W.sum())*W
        G=4*(L.sum(1)[:,None]*Y-L@Y)
        mom=0.5 if t<250 else 0.8
        inc=mom*inc-lr*G; Y+=inc; Y-=Y.mean(0)
        if t==249: P/=12.0
    return Y
def mmd2(A,B,rng,nsub=120):
    A=A[rng.choice(len(A),min(nsub,len(A)),replace=False)]
    B=B[rng.choice(len(B),min(nsub,len(B)),replace=False)]
    D=np.concatenate([((A[:,None,:]-A[None,:,:])**2).sum(2).ravel(),
                      ((B[:,None,:]-B[None,:,:])**2).sum(2).ravel()])
    sig=np.sqrt(np.median(D[D>0]))+1e-9
    def k(X,Y): return np.exp(-((X[:,None,:]-Y[None,:,:])**2).sum(2)/(2*sig*sig))
    return float(k(A,A).mean()+k(B,B).mean()-2*k(A,B).mean())
def nc_acc(X,y,rng,frac_test=0.4,reps=5):
    cs=np.unique(y)
    if len(cs)<2: return np.nan
    acc=[]
    for _ in range(reps):
        idx=rng.permutation(len(X)); te=idx[:int(len(X)*frac_test)]; tr=idx[int(len(X)*frac_test):]
        mu=np.stack([X[tr[y[tr]==c]].mean(0) for c in cs])
        acc.append((cs[((X[te][:,None,:]-mu[None,:,:])**2).sum(2).argmin(1)]==y[te]).mean())
    return float(np.mean(acc))

def load_col(fam, task):
    """subject-stem -> dict(X=features, se=session id per window, src)"""
    out={}
    for f in sorted((DAT/fam/task/'model_input_no3d').glob('*.npz')):
        z=np.load(f); n=z['eeg'].shape[0]
        if 'session' in z.files:
            se=z['session'].astype(int).ravel(); src='key'
        else:
            se=np.repeat(np.arange(n//WPS+1),WPS)[:n]; src='wps%d'%WPS
        out[f.stem]=dict(X=feats(z), se=se, src=src)
    return out

rng=np.random.default_rng(11)
pal=plt.get_cmap('tab20')

# ---------------- load + stats, per column ----------------
for col in COLS:
    cache=load_col(col['fam'],col['task']); col['cache']=cache
    subs=list(cache); col['subs']=subs; col['nsubj']=len(subs)
    col['src']=cache[subs[0]]['src']
    kper=[len(np.unique(cache[s]['se'])) for s in subs]
    col['kper']=kper
    # example subject for row 2: first with max session count
    col['ex']=subs[int(np.argmax(kper))]
    # subject-ID decode (all windows pooled)
    Xa=np.concatenate([cache[s]['X'] for s in subs])
    ya=np.concatenate([np.full(len(cache[s]['X']),i) for i,s in enumerate(subs)])
    col['acc_subj']=nc_acc(zg(Xa),ya,rng)
    # session-ID decode per subject + session-session MMD
    ses_acc=[]; ses_k=[]
    smax=max(3,int(np.max([cache[s]['se'].max() for s in subs]))+1)
    vals={(i,j):[] for i in range(smax) for j in range(smax)}
    for s in subs:
        X=cache[s]['X']; se=cache[s]['se']; ks=np.unique(se)
        if len(ks)>=2:
            ses_acc.append(nc_acc(zg(X),se,rng)); ses_k.append(len(ks))
        Xz=zg(X)
        for i in ks:
            for j in ks:
                vals[(int(i),int(j))].append(mmd2(Xz[se==i],Xz[se==j],rng))
    mat=np.full((smax,smax),np.nan)
    npair={}
    for (i,j),v in vals.items():
        if v: mat[i,j]=np.median(v); npair[(i,j)]=len(v)
    col['mat']=mat; col['ses_acc']=np.array(ses_acc); col['ses_k']=ses_k
    col['ses_chance']=float(np.median([1.0/k for k in ses_k])) if ses_k else np.nan
    off=[mat[i,j] for i in range(smax) for j in range(smax) if i!=j and not np.isnan(mat[i,j])]
    col['mmd_off']=float(np.median(off)) if off else np.nan
    print('%s/%s: n_subj=%d src=%s | sessions/subj %s | ex=%s | subj-ID %.1f%% (ch %.1f) | sess-ID med %.1f%% (ch %.1f, %d subj) | MMD^2 off-diag med %.3f'
          %(col['fam'],col['task'],col['nsubj'],col['src'],
            {k:kper.count(k) for k in sorted(set(kper))},col['ex'],
            col['acc_subj']*100,100/col['nsubj'],
            np.nanmedian(col['ses_acc'])*100 if len(ses_acc) else np.nan,
            col['ses_chance']*100,len(ses_acc),col['mmd_off']))

# ---------------- figure ----------------
from matplotlib.lines import Line2D
fig=plt.figure(figsize=(10.5,6.0))
gs=fig.add_gridspec(3,4,height_ratios=[1.05,1.05,1.0],wspace=0.16,hspace=0.36,
                    left=0.052,right=0.995,top=0.85,bottom=0.105)

def thin_frame(ax):
    """no ticks, keep a light thin frame (t-SNE housekeeping)."""
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('#c9ced6'); sp.set_linewidth(0.7)

def stat_note(ax,txt):
    """CAAL-style embedded bold stat, small white halo for legibility."""
    ax.text(0.04,0.055,txt,transform=ax.transAxes,fontsize=7.2,fontweight='bold',
            color='#1c2b3a',va='bottom',ha='left',linespacing=1.15,
            bbox=dict(fc='white',ec='none',alpha=0.78,pad=1.4))

for ci,col in enumerate(COLS):
    cache=col['cache']; subs=col['subs']
    # ---- row 1: t-SNE by subject
    ax=fig.add_subplot(gs[0,ci])
    PANEL=subs[:N_SUB]
    per=max(1,N_PTS//len(PANEL))
    Xi=[]; yi=[]
    for i,s in enumerate(PANEL):
        X=cache[s]['X']; take=min(per,len(X))
        ii=rng.choice(len(X),take,replace=False)
        Xi.append(X[ii]); yi.append(np.full(take,i))
    Xr=np.concatenate(Xi); yr=np.concatenate(yi)
    Z=tsne2(Xr,seed=ci)
    for i,s in enumerate(PANEL):
        m=yr==i
        ax.scatter(Z[m,0],Z[m,1],s=4.5,color=pal(i),alpha=.5,linewidths=0)
    ax.set_title(col['tag'],fontsize=8,pad=3)
    stat_note(ax,f'subj-ID acc\n= {col["acc_subj"]*100:.0f}%')
    thin_frame(ax)
    if ci==0: ax.set_ylabel('(a) t-SNE: subject',fontsize=7)

    # ---- row 2: t-SNE by session (example subject)
    ax=fig.add_subplot(gs[1,ci])
    ex=col['ex']; Xb=cache[ex]['X']; se=cache[ex]['se']
    ks=np.unique(se)
    if len(ks)>=2:
        Zb=tsne2(Xb,seed=10+ci)
        for si in ks:
            ax.scatter(Zb[se==si,0],Zb[se==si,1],s=5.5,color=SESCOL[int(si)%3],
                       alpha=.55,linewidths=0)
        acc_ex=nc_acc(zg(Xb),se,rng)
        stat_note(ax,f'sess-ID acc\n= {acc_ex*100:.0f}%')
        ttl=f'{ex}  ({len(ks)} sessions)'
    else:
        ax.text(0.5,0.5,'n/a\n(<2 sessions)',transform=ax.transAxes,ha='center',
                va='center',fontsize=7,color='#888')
        ttl=ex
    ax.set_title(ttl,fontsize=6.8,pad=2,color='#444')
    thin_frame(ax)
    if ci==0: ax.set_ylabel('(b) t-SNE: session',fontsize=7)

# ---- row 3: three consolidated panels spanning all 4 columns
sub=gs[2,:].subgridspec(1,3,width_ratios=[0.34,0.27,0.39],wspace=0.3)
fam_x=np.arange(len(COLS))

# (c) left: subject-ID vs session-ID decode, grouped bars vs chance
axC=fig.add_subplot(sub[0])
bw=0.34
subj_vals=np.array([c['acc_subj']*100 for c in COLS])
sess_vals=np.array([np.nanmedian(c['ses_acc'])*100 if len(c['ses_acc']) else np.nan
                    for c in COLS])
subj_ch=np.array([100/c['nsubj'] for c in COLS])
sess_ch=np.array([c['ses_chance']*100 for c in COLS])
axC.bar(fam_x-bw/2-0.02,subj_vals,bw,color=SUBC,label='subject ID')
axC.bar(fam_x+bw/2+0.02,sess_vals,bw,color=SESC,label='session ID (med)')
for i in range(len(COLS)):
    for xc,ch,cc in ((fam_x[i]-bw/2-0.02,subj_ch[i],'#16324f'),
                     (fam_x[i]+bw/2+0.02,sess_ch[i],'#7e3f12')):
        if not np.isnan(ch):
            axC.plot([xc-bw*0.56,xc+bw*0.56],[ch,ch],color=cc,
                     ls=(0,(2,1.5)),lw=1.2,zorder=5)
    axC.text(fam_x[i]-bw/2-0.02,subj_vals[i]+2,f'{subj_vals[i]:.0f}',
             ha='center',fontsize=7)
    if not np.isnan(sess_vals[i]):
        axC.text(fam_x[i]+bw/2+0.02,sess_vals[i]+2,f'{sess_vals[i]:.0f}',
                 ha='center',fontsize=7)
axC.set_xticks(fam_x)
axC.set_xticklabels([c['tag'] for c in COLS],fontsize=7)
axC.tick_params(axis='x',length=0,pad=2)
axC.set_ylim(0,108); axC.set_yticks([0,25,50,75,100])
axC.set_ylabel('decode acc. (%)',fontsize=8)
axC.grid(axis='y',color='#eef1f4',lw=.6); axC.set_axisbelow(True)
for sp in ('top','right'): axC.spines[sp].set_visible(False)
axC.legend(fontsize=6.5,frameon=False,loc='upper left',handlelength=1.2,
           borderaxespad=0.1)
axC.set_title('(c) identity decode vs chance (dotted = chance level)',
              fontsize=8,loc='left',pad=3)

# (d) right: session-pair MMD^2 (subject median), grouped bars, log scale
axD=fig.add_subplot(sub[1])
pairs=[(0,1,'s1$-$s2'),(0,2,'s1$-$s3'),(1,2,'s2$-$s3')]
pc=['#a6b8ce','#315E91','#6d8aae']
bw2=0.25; allv=[]
for k,(i,j,lab) in enumerate(pairs):
    xs=[]; vs=[]
    for fi,c in enumerate(COLS):
        v=c['mat'][i,j] if c['mat'].shape[0]>max(i,j) else np.nan
        if not np.isnan(v):
            xs.append(fam_x[fi]+(k-1)*(bw2+0.04)); vs.append(v); allv.append(v)
    axD.bar(xs,vs,bw2,color=pc[k],label=lab)
    for x,v in zip(xs,vs):
        axD.text(x,v*1.15,f'{v:.2g}',ha='center',va='bottom',fontsize=6.4)
axD.set_yscale('log')
lo,hi=min(allv)*0.55,max(allv)*2.6
axD.set_ylim(lo,hi)
cand=np.array([0.005,0.01,0.02,0.05,0.1,0.2,0.5,1.0])
tk=cand[(cand>=lo)&(cand<=hi)]
while len(tk)>4: tk=tk[::2]          # thin to a sparse tidy set
axD.set_yticks(tk)
axD.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'{v:g}'))
axD.yaxis.set_minor_formatter(plt.NullFormatter())
axD.set_xticks(fam_x)
axD.set_xticklabels([c['tag'] for c in COLS],fontsize=7)
axD.tick_params(axis='x',length=0,pad=2)
axD.set_ylabel('session MMD$^2$ (log scale)',fontsize=8)
axD.grid(axis='y',which='major',color='#eef1f4',lw=.6); axD.set_axisbelow(True)
for sp in ('top','right'): axD.spines[sp].set_visible(False)
axD.legend(fontsize=6.5,frameon=False,loc='upper left',handlelength=1.2,
           borderaxespad=0.1)
axD.set_title('(d) session-pair MMD$^2$ (subject median)',fontsize=8,loc='left',pad=3)

# (e) right: per-dataset session-pair MMD^2 matrices as ONE strip heatmap
axE=fig.add_subplot(sub[2])
axE.set_title('(e) session-pair MMD$^2$ matrices (log colour)',
              fontsize=8,loc='left',pad=14)
mats=[np.asarray(c['mat'],dtype=float) for c in COLS]
NR=max(m.shape[0] for m in mats)
mats=[np.pad(m,((0,NR-m.shape[0]),(0,NR-m.shape[1])),constant_values=np.nan)
      for m in mats]
allm=np.stack(mats)
vmax=float(np.nanmax(allm)); pos=allm[allm>0]
vmin=max(float(np.nanmin(pos))*0.8,1e-4) if pos.size else 1e-3
norm=plt.cm.colors.LogNorm(vmin=vmin,vmax=vmax)
cmap=plt.cm.Blues.copy(); cmap.set_bad('#f2f4f6')
GAP=1; blocks=[]; xt=[]; colpos=0; fam_spans=[]
for fi,m in enumerate(mats):
    fam_spans.append((colpos,colpos+m.shape[1]-1))
    for j in range(m.shape[1]):
        xt.append(colpos+j)
    blocks.append(m); colpos+=m.shape[1]
    if fi<len(mats)-1:
        blocks.append(np.full((NR,GAP),np.nan)); colpos+=GAP
M=np.concatenate(blocks,axis=1)
mm=np.ma.masked_invalid(np.clip(M,vmin,None))
axE.imshow(mm,cmap=cmap,norm=norm,aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v=M[i,j]
        if np.isnan(v): continue
        axE.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=6.6,
                 color='white' if norm(max(v,vmin))>0.6 else '#20303f')
axE.set_yticks(range(NR))
axE.set_yticklabels([f's{i+1}' for i in range(NR)],fontsize=6.8)
axE.set_xticks(xt)
axE.set_xticklabels([f's{j%NR+1}' for j in range(len(xt))],fontsize=6.8)
axE.tick_params(length=0,pad=1.5)
# block separators + family labels above each block
for fi,(a,b) in enumerate(fam_spans):
    if fi: axE.axvline(a-0.5,color='white',lw=2.4)
    axE.text((a+b)/2,-0.75,COLS[fi]['tag'].replace('\n',' '),
             ha='center',va='bottom',fontsize=6.8,color='#1c2b3a',
             clip_on=False)
for sp in axE.spines.values():
    sp.set_color('#c9ced6'); sp.set_linewidth(0.6)
axE.set_ylim(NR-0.5,-0.5)

fig.suptitle('Subject and session signatures in processed windows',
             fontsize=9.5,y=0.985)
hs=[Line2D([],[],marker='o',ls='',mfc='#8d99a8',mec='none',markersize=4.5,
           label='one subject (row 1)')]
hs+=[Line2D([],[],marker='o',ls='',mfc=SESCOL[i],mec='none',markersize=4.5,
            label=f'session {i+1} (row 2)') for i in range(3)]
fig.legend(handles=hs,loc='upper center',bbox_to_anchor=(0.5,0.928),ncol=4,
           frameon=False,fontsize=6.8,handletextpad=0.3,columnspacing=1.6,
           borderaxespad=0)
for ext in ('pdf','svg','png'):
    fig.savefig(OUT/f'fig19_session_shift.{ext}',dpi=300)
print('saved fig19_session_shift (10.5x6.0in)')
for col in COLS:
    m=col['mat']
    print('  %-9s %-7s subj-ID %5.1f%% (ch %.1f) | sess-ID med %5.1f%% (ch %.1f, %d subj) | MMD^2 s1s2 %.3f s1s3 %.3f s2s3 %.3f'
          %(col['fam'],col['task'],col['acc_subj']*100,100/col['nsubj'],
            np.nanmedian(col['ses_acc'])*100 if len(col['ses_acc']) else np.nan,
            col['ses_chance']*100,len(col['ses_acc']),
            m[0,1] if m.shape[0]>1 else np.nan,
            m[0,2] if m.shape[0]>2 else np.nan,
            m[1,2] if m.shape[0]>2 else np.nan))
