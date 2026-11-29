"""fig17_confusion_grid: aggregate P2 confusion matrices, model x task.

Single shared matrix in the style of CAAL Fig.5 / MSTFDN Fig.16: one row per
candidate model (display names on the left edge), one column band per task
(bold heads on the top edge).  Each stratum is a 2x2 row-normalised confusion
tile; matrix cells carry the row percentage (bold on the diagonal) and the
pooled count in parentheses, and a footer strip gives the stratum macro-F1
(plus the constant-prediction share for degenerate strata).  Degenerate
strata (>=50% constant-prediction jobs) are flooded light red instead of a
thin frame; strata with no eligible jobs are flat grey with no glyph,
matching the missing-cell convention of fig11/fig14.  One horizontal
colourbar is shared by all tiles.

Data: result_rows.jsonl class_metrics.confusion (admission+dedup via
analysis_common). Output: figures/fig17_confusion_grid.{pdf,svg,png}
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Patch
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
 'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,
 'axes.unicode_minus':False,'savefig.facecolor':'white'})

MODELS=['early_concat','late_vote','sta_net_v2','efmlnet','eca_fusion_v2','efnet_v2','caal_v2','tafn']
TASKS =['MA','MI','WG','DSR','DS7_FULL','DS7_NBMA']

conf=defaultdict(lambda: None); const=defaultdict(list); f1=defaultdict(list)
for r in load_rows():
    if protocol(r)!='P2' or modality(r)!='multimodal': continue
    k=(model(r),r.get('task'))
    if k[0] not in MODELS or k[1] not in TASKS: continue
    cm=(r.get('class_metrics') or {})
    m=cm.get('confusion')
    if not m: continue
    if conf[k] is None: conf[k]=np.zeros((len(m),len(m)),dtype=float)
    for i,rr in enumerate(m):
        for j,x in enumerate(rr): conf[k][i][j]+=x
    if cm.get('constant_pred'): const[k].append(1.0)
    else: const[k].append(0.0)
    if isinstance(r.get('test_macro_f1'),(int,float)): f1[k].append(r['test_macro_f1'])

ncell=[k for k in conf if conf[k] is not None]
print('cells:',len(ncell))

# ---------------------------------------------------------------- style -----
INK     = '#1d3557'
FAINT   = '#8fa3b8'
RED     = '#c0392b'
DEG_FC  = '#f6d7d1'          # degenerate stratum: light red flood fill
MISS_FC = '#e9e9e9'          # no eligible jobs: flat grey (fig11/fig14 style)
TILE_EC = '#dbe3eb'
FOOT_C  = '#5a6b7a'
cmap = LinearSegmentedColormap.from_list('cf', ['#ffffff', '#dfeaf5', '#9dbfdd', '#315E91'])

def text_colors(v):
    """Adaptive annotation colours: white on dark cells, ink on light."""
    r, g, b, _ = cmap(v)
    dark = (0.299*r + 0.587*g + 0.114*b) < 0.55
    return ('#ffffff', '#d5e2f0') if dark else (INK, '#54708c')

# --------------------------------------------------------------- geometry ---
nR, nC = len(MODELS), len(TASKS)
BW  = 2.0                       # tile width  (2 predicted-class columns)
FS  = 0.55                      # footer strip height (F1 / const annotation)
GX, GY = 0.18, 0.16             # white gaps between task / model bands
MX, MT, MB = 0.07, 0.07, 0.07   # cell-block inset inside a tile
WX  = nC*BW + (nC-1)*GX
WY  = nR*(2+FS) + (nR-1)*GY
LM, HT = 2.1, 1.40              # left gutter (row heads) / top gutter (col heads)
CW  = (BW-2*MX)/2               # matrix-cell width
CH  = (2-MT-MB)/2               # matrix-cell height

FIGW, FIGH = 8.0, 9.35
fig = plt.figure(figsize=(FIGW, FIGH))
ax = fig.add_axes([0.015, 0.100, 0.962, 0.830])
ax.set_xlim(-LM, WX); ax.set_ylim(-0.15, WY+HT)
ax.axis('off')

# ----------------------------------------------------------------- tiles ----
for ri, mdl in enumerate(MODELS):
    yt  = WY - ri*(2+FS+GY)          # top edge of this model band
    cy1 = yt - MT                    # top edge of the 2x2 cell block
    cy0 = yt - 2 + MB                # bottom edge of the cell block
    fy  = yt - 2 - FS/2              # footer-strip centre line
    for ci, task in enumerate(TASKS):
        bx = ci*(BW+GX)
        k = (mdl, task); m = conf[k]
        cr = sum(const[k])/len(const[k]) if const[k] else 0
        deg = m is not None and cr >= 0.5
        mf = sum(f1[k])/len(f1[k]) if f1[k] else float('nan')

        if m is None:                # missing stratum: flat grey, no glyph
            ax.add_patch(Rectangle((bx, yt-2-FS), BW, 2+FS,
                                   fc=MISS_FC, ec='#d9d9d9', lw=0.6,
                                   zorder=1))
            continue

        ax.add_patch(Rectangle((bx, yt-2-FS), BW, 2+FS,
                               fc=DEG_FC if deg else 'white',
                               ec=RED if deg else TILE_EC,
                               lw=1.0 if deg else 0.7, zorder=1))

        rowsum = m.sum(axis=1, keepdims=True); rowsum[rowsum == 0] = 1
        nrm = m/rowsum
        for i in range(2):
            for j in range(2):
                x = bx + MX + j*CW
                y = cy1 - (i+1)*CH
                v = float(nrm[i, j])
                ax.add_patch(Rectangle((x, y), CW, CH, fc=cmap(v),
                                       ec='white', lw=1.0, zorder=2))
                c1, c2 = text_colors(v)
                ax.text(x+CW/2, y+CH*0.66, f'{v*100:.0f}%',
                        ha='center', va='center', fontsize=6.6, color=c1,
                        zorder=3,
                        fontweight='bold' if i == j else 'normal')
                ax.text(x+CW/2, y+CH*0.30, f'({int(round(m[i, j])):,})',
                        ha='center', va='center', fontsize=5.0, color=c2,
                        zorder=3)

        txt = f'F1 {mf:.2f}' if np.isfinite(mf) else ''
        if deg:
            ax.text(bx+BW/2, fy, txt + f' · const {cr*100:.0f}%',
                    ha='center', va='center', fontsize=4.9, color=RED,
                    fontweight='bold', zorder=3)
        elif txt:
            ax.text(bx+BW/2, fy, txt, ha='center', va='center',
                    fontsize=4.9, color=FOOT_C, zorder=3)

# --------------------------------------------------------- headers / ticks --
# thin black frame around the whole matrix
ax.add_patch(Rectangle((0, 0), WX, WY, fill=False, ec='#333333',
                       lw=1.0, zorder=4))

for ci, task in enumerate(TASKS):            # task names, bold, top-centred
    bx = ci*(BW+GX)
    ax.text(bx+BW/2, WY+0.82, task, ha='center', va='center',
            fontsize=10, fontweight='bold', color='black')
    for j in range(2):                        # predicted-class indices
        ax.text(bx+MX+CW/2+j*CW, WY+0.26, f'{j}',
                ha='center', va='center', fontsize=4.8, color=FAINT)
ax.text(-0.35, WY+0.26, 'pred', ha='right', va='center',
        fontsize=5.5, color='#4d5b67')
ax.text(-0.35, WY+0.82, 'task', ha='right', va='center',
        fontsize=5.5, color='#4d5b67')

for ri, mdl in enumerate(MODELS):            # model names, bold, left edge
    yt  = WY - ri*(2+FS+GY)
    cy1 = yt - MT
    ax.text(-0.45, yt-(2+FS)/2, disp(mdl), ha='right', va='center',
            fontsize=9.5, fontweight='bold', color='black')
    for i in range(2):                        # true-class indices
        ax.text(-0.20, cy1-CH/2-i*CH, f'{i}',
                ha='center', va='center', fontsize=4.8, color=FAINT)
ax.text(-1.98, WY/2, 'true', ha='center', va='center', rotation=90,
        fontsize=5.5, color='#4d5b67')

# ------------------------------------------------------------- furniture ----
fig.text(0.5, 0.980,
         'P2 confusion matrices per candidate×task',
         ha='center', fontsize=10.5, color='black')

# shared colourbar: row proportion
cax = fig.add_axes([0.615, 0.038, 0.23, 0.012])
sm = matplotlib.cm.ScalarMappable(cmap=cmap,
                                  norm=matplotlib.colors.Normalize(0, 1))
cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=6, length=2, pad=1.5)
cb.set_label('row proportion', fontsize=6.8, color='#4d5b67', labelpad=2)
cb.outline.set_edgecolor('#c3ccd4'); cb.outline.set_linewidth(0.6)

# legend: degenerate fill + missing-stratum meaning
lg = fig.legend(handles=[
        Patch(fc=DEG_FC, ec=RED, lw=1.0,
              label='degenerate stratum: at least 50% constant-prediction '
                    'jobs (red fill)'),
        Patch(fc=MISS_FC, ec='#c9c9c9', lw=0.7,
              label='stratum with no eligible jobs')],
        loc='lower left', bbox_to_anchor=(0.018, 0.014), fontsize=6.6,
        frameon=False, handletextpad=0.5, borderaxespad=0)
for t in lg.get_texts(): t.set_color('#4d5b67')

for ext in ('pdf', 'svg', 'png'):
    fig.savefig(OUT/f'fig17_confusion_grid.{ext}', dpi=300)
print('saved fig17_confusion_grid')
