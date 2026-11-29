"""fig26: EEG-fNIRS decoding literature by publication year.

(a) OpenAlex census proxy: works matching
    title_and_abstract.search: 'eeg fnirs' AND
    (fusion | classif* | decod* | bci | 'brain-computer interface' |
     'deep learning' | 'neural network')
    grouped by publication_year, queried 2026-11-16. 2026 is
    year-to-date: the hatched bar extension is a linear run-rate
    projection to year end (178 observed at day 320 -> ~203).
    Light bars = works/yr; line = cumulative (dashed = projected).
(b) Our 25-paper audited corpus (same set as fig08_survey_protocol /
    Table tab:survey), stacked by reported primary protocol tier.

Outputs: figures/fig26_field_growth.{pdf,svg,png}
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(r"D:/EEG-fNIRS/figures") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS/figures")
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
 'legend.fontsize':7,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})

C={'P1':'#1B3D6E','P1t':'#2A8C8C','P2':'#3A8B3A','P3':'#D55E00'}

# OpenAlex title+abstract query snapshot 2026-11-16 (see docstring)
OA={2007:2,2010:4,2011:6,2013:5,2014:10,2015:17,2016:11,2017:25,2018:26,
    2019:35,2020:29,2021:37,2022:30,2023:42,2024:75,2025:131,2026:178}

# audited corpus = the 25 EEG-fNIRS rows of manuscript Table tab:survey
# (venue year, primary protocol tier as labeled there; GIAFormer EDA excluded)
CORPUS=[
 (2018,'P1t'),                                     # Chiarelli DNN
 (2020,'P1'),                                      # fNIRS-DCNN
 (2022,'P1'),(2022,'P1'),                          # FGANet, HE-M2NN
 (2023,'P1'),(2023,'P1'),                          # Xu, Corr-Filter
 (2024,'P1t'),(2024,'P1'),(2024,'P1'),(2024,'P1t'),# TAFN,EF-Net,GCN-Caps,BSPC'24
 (2025,'P3'),(2025,'P2'),(2025,'P2'),(2025,'P1'),  # EFMLNet,STA,TSF,ECA
 (2025,'P1t'),(2025,'P1'),(2025,'P3'),(2025,'P1'), # EFDF,DeepSync,TSMMF,MBC
 (2025,'P3'),(2025,'P3'),                          # CMA, EF-CapsDGCN(EMBC'25)
 (2026,'P1t'),(2026,'P1t'),(2026,'P3'),            # MSTFDN,CAAL,ASAC
 (2026,'P1'),(2026,'P1t'),                         # DBSTFN,MGFNet
]
YEARS=list(range(2007,2027))

fig,(ax,bx)=plt.subplots(1,2,figsize=(7.2,2.7),
                         gridspec_kw={'width_ratios':[1.55,1]})
fig.subplots_adjust(left=0.065,right=0.985,top=0.86,bottom=0.16,wspace=0.28)

# ---- (a) OpenAlex census ----
xs=np.array(YEARS); ys=np.array([OA.get(y,0) for y in YEARS])
ax.bar(xs,ys,color='#9db4d0',ec='#315E91',lw=.5,width=0.82,zorder=3,
       label='works per year')
# 2026 year-to-date -> linear run-rate projection to year end
SNAP_DOY=320                                  # 2026-11-16
proj26=int(round(OA[2026]*365/SNAP_DOY))
ax.bar([2026],[proj26-OA[2026]],bottom=[OA[2026]],color='#c8d6e8',
       ec='#315E91',lw=.5,width=0.82,hatch='////',zorder=3)
cum=np.cumsum(ys)
cum_proj=cum[-1]-OA[2026]+proj26
ax2=ax.twinx()
ax2.plot(xs,cum,color='#1B3D6E',lw=1.3,zorder=4)
ax2.plot([2025,2026],[cum[-2],cum_proj],color='#1B3D6E',lw=1.1,
         ls='--',zorder=4)
ax2.plot([2026],[cum_proj],marker='o',ms=3,mfc='white',mec='#1B3D6E',
         zorder=5)
ax2.set_ylabel('cumulative works',color='#1B3D6E')
ax2.tick_params(axis='y',colors='#1B3D6E',labelsize=7.5)
ax2.spines['top'].set_visible(False)
ax2.set_ylim(0,cum_proj*1.06)
for yr in (2018,2023):
    i=yr-2007
    ax.text(yr,ys[i]+4,str(ys[i]),ha='center',fontsize=6.3,color='#1B3D6E')
ax.text(2026,proj26+4,f'{OA[2026]}→{proj26}*',ha='center',fontsize=6.3,
        color='#1B3D6E')
ax.text(2025.6,ys[-2]+8,str(cum_proj)+chr(10)+"proj. total*",fontsize=6.3,color="#1B3D6E",
        ha='right')
ax.set_xlim(2006.5,2026.6); ax.set_ylim(0,proj26*1.18)
ax.set_xticks(range(2008,2027,2))
ax.set_ylabel('works / year'); ax.set_xlabel('publication year')
ax.grid(axis='y',ls=':',lw=.4,c='#d4d4d4'); ax.set_axisbelow(True)
for s in ('top',): ax.spines[s].set_visible(False)
ax.tick_params(direction='out',length=3,width=.8)
ax.set_title('(a) OpenAlex census: EEG–fNIRS decoding context',loc='left')
ax.text(0.02,0.97,'query: title+abstract "eeg fnirs" AND\n(fusion|classif*|decod*|bci|BCI|deep learning|NN)\nsnapshot 2026-11-16; *2026 YTD + linear proj.',
        transform=ax.transAxes,fontsize=5.4,va='top',color='#555555')

# ---- (b) audited corpus stacked by protocol tier ----
tiers=['P1','P1t','P2','P3']
cy=list(range(2018,2027))
cnt={t:[0]*len(cy) for t in tiers}
for yr,t in CORPUS: cnt[t][cy.index(yr)]+=1
bot=np.zeros(len(cy))
for t in tiers:
    bx.bar(cy,cnt[t],bottom=bot,color=C[t],ec='white',lw=.4,width=0.8,
           label=t)
    bot+=np.array(cnt[t])
bx.set_xticks(range(2018,2027,2))
bx.set_ylabel('papers'); bx.set_xlabel('publication year')
bx.set_ylim(0,bot.max()*1.22)
bx.grid(axis='y',ls=':',lw=.4,c='#d4d4d4'); bx.set_axisbelow(True)
for s in ('top','right'): bx.spines[s].set_visible(False)
bx.tick_params(direction='out',length=3,width=.8)
bx.set_title('(b) audited corpus by protocol tier',loc='left')
bx.legend(frameon=False,loc='upper left',handlelength=1.2,borderaxespad=0.1)
for i,yv in enumerate(cy):
    if bot[i]>0:
        bx.text(yv,bot[i]+0.15,int(bot[i]),ha='center',fontsize=6.3)

for suf in ('pdf','svg','png'):
    fig.savefig(OUT/f'fig26_field_growth.{suf}',dpi=300,facecolor='white',
                bbox_inches='tight')
plt.close(fig)
print('saved fig26_field_growth.{pdf,svg,png}')
