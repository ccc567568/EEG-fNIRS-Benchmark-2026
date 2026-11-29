"""fig20_loss_curves (appendix): training dynamics by protocol on task MA.

Semantic trellis (Information-Fusion style, cf. MSTFDN row bars / CAAL
column headers + zoom insets):

* COLUMN = model.  Row 1 holds the eight multimodal (EEG+fNIRS) models in
  manuscript order; row 2 holds each model's own-architecture EEG arm in the
  SAME column as its parent (``X`` over ``X (EEG)``), so a column read
  top-to-bottom compares multimodal vs EEG-only training dynamics of one
  architecture.  Row 3 = EEG-only references, row 4 = fNIRS-only references.
  Every panel title is a bold canonical name via ``disp()``; row-1 titles act
  as the column headers.
* ROW = data condition.  A coloured vertical bar + bold rotated label on the
  left margin names each row (MSTFDN purple-bar vocabulary); faint dashed
  rules separate the rows.  The ``loss`` y-label is printed once per row, on
  the row-head panel only.
* One panel per model: mean train loss (solid) and mean val loss (dashed) vs
  epoch for every protocol the model ran, averaged over up to MAX_JOBS job
  logs per (model, protocol) cell, with a light +-1 s.e. band.  Mean curves
  and band edges get a mild Savitzky-Golay polish (win=11, poly=2).
* Bold in-panel ``best P2 = X`` gives the median (over P2 jobs) val_f1 at the
  best-epoch (argmin val_loss) -- the number the checkpoint rule selects on;
  omitted when the model has no usable P2 logs.
* CAAL Fig.11-style tail zoom: the TAIL_ZOOM panels with the most active
  convergence tail get a thin black-framed inset magnifying the last ~30% of
  epochs (mean curves only), connected to the parent panel by dashed leaders.

Early-stopped jobs contribute only up to their last epoch (nan-mean); a small
tick on each panel's x-axis marks the median last epoch per protocol.

Y limits are FREE per panel but winsorized: most panels span ~0-3.5, while
he_m2nn_eeg val loss diverges to ~1.2e4.  Each panel is capped at
1.12 x max(values <= 6 x initial loss) -- a scale no healthy panel ever hits
-- and any curve that leaves the cap is marked with an off-scale caret plus a
"val -> ~1.2x10^4" note, so divergence is reported honestly without wrecking
readability.  (Log-y was rejected: train ~1e-4 and val ~1e4 would need ~8
decades and flatten every panel.)

Source: /mnt/d/STA-Net/bench/logs/*.log  (filenames MODEL_TASK_PROT_<tail>.log;
log lines `epoch=N/200 loss=.. train_acc=.. val_acc=.. val_f1=.. val_loss=..`).
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from pathlib import Path
import os, re, sys, warnings
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_names import disp, NAMES

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
LOGS = Path("/mnt/d/STA-Net/bench/logs")
if not LOGS.exists():
    LOGS = Path(r"D:/STA-Net/bench/logs")
OUT = ROOT/"figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
 'mathtext.fontset':'stix','text.usetex':False,'font.size':9,
 'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':6.4,'ytick.labelsize':6.4,
 'axes.unicode_minus':False,'axes.edgecolor':'#666666','axes.linewidth':0.7,
 'xtick.color':'#555555','ytick.color':'#555555','savefig.facecolor':'white'})

TASK = 'MA'           # typical task: 23 models x {P1,P1t,P2,P3,E2}
MAX_JOBS = 8          # representative jobs averaged per model x protocol cell
MAX_EPOCH = 200
SMOOTH_W = 11         # savgol window (epochs); <= len, forced odd
CAP_MULT = 6.0        # winsor cap = 1.12 x max(values <= CAP_MULT x initial)
CLIP_ANNOT_MAX = 3    # max "off-scale" notes per panel
TAIL_ZOOM = 3         # panels that get a late-epoch zoom inset
TAIL_FRAC = 0.70      # zoom window = last 30% of epochs

PCOL  = {'P1':'#315E91','P1t':'#4aa3c7','P2':'#e07b39',
         'P3':'#3a7d5c','E2':'#7f7f7f','E4':'#555555'}
PORDER = ['P1','P1t','P2','P3','E2','E4']

# ---- row semantics: data condition per row ---------------------------------
# 'multi' = EEG+fNIRS model, 'arm' = its EEG-only arm (column-aligned under
# the parent), 'eeg'/'fnirs' = single-modality reference models.
EEG_ONLY_IDS = {'eegnet_v2', 'eegnet_v2w', 'eegnet_v2x', 'eeg_logvar',
                'conformer', 'csp_lda', 'riem_mdm_le'}
ROW_STYLE = {          # row key -> (left-margin label, bar colour)
    'multi': ('Multimodal\n(EEG+fNIRS)',  '#5e3c99'),
    'arm':   ('EEG-only arm\n(same column)', '#998ec3'),
    'eeg':   ('EEG-only\nreference',      '#4a7a96'),
    'fnirs': ('fNIRS-only\nreference',    '#a0662c'),
}
ROW_KEYS = ['multi', 'arm', 'eeg', 'fnirs']

FNAME = re.compile(r'^(?P<model>.+)_{}_(?P<prot>P1t|P1|P2|P3|E2|E4)_.+\.log$'
                   .format(TASK))
EPOCH = re.compile(r'epoch=(\d+)/(\d+)\s+loss=(\S+).*?val_loss=(\S+)')
F1RE  = re.compile(r'val_f1=(\S+)')


def parse_log(path):
    """-> (ep, train_loss, val_loss, val_f1) arrays; []s if no epoch lines."""
    ep, tr, vl, vf = [], [], [], []
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            m = EPOCH.match(line)
            if m:
                ep.append(int(m.group(1)))
                tr.append(float(m.group(3)))
                vl.append(float(m.group(4)))
                f = F1RE.search(line)
                vf.append(float(f.group(1)) if f else np.nan)
    return ep, tr, vl, vf


def smooth(y):
    """Mild Savitzky-Golay polish on the finite prefix of a mean curve."""
    y = np.asarray(y, dtype=float)
    n = np.isfinite(y).sum()
    if n < 5:
        return y
    w = min(SMOOTH_W, n if n % 2 else n-1)
    out = y.copy()
    idx = np.isfinite(y)
    out[idx] = savgol_filter(y[idx], w, 2, mode='interp')
    return out


def model_order(models):
    """Manuscript order: NAMES dict order; each X_eeg right after its X."""
    base = [m for m in NAMES if m in models]
    extra = sorted(m for m in models if m not in NAMES and not m.endswith('_eeg'))
    order = []
    for m in base + extra:
        order.append(m)
        if m + '_eeg' in models:
            order.append(m + '_eeg')
    order += sorted(m for m in models if m not in order)
    return order


def row_of(m):
    """Row key for the trellis (data condition)."""
    if m.endswith('_eeg'):
        return 'arm'
    if m in EEG_ONLY_IDS:
        return 'eeg'
    if m.startswith('fnirs'):
        return 'fnirs'
    return 'multi'


def build_rows(models):
    """-> list of (row_key, [model|None per column]).

    The 'arm' row is column-aligned with 'multi': position j holds the EEG arm
    of the parent in multi[j], or None if that arm was never benchmarked, so
    parent/arm pairs always share a column.  Other rows are left-packed.
    """
    mset = set(models)
    order = model_order(models)
    rows, colmap = [], {}

    multi = [m for m in order if row_of(m) == 'multi']
    rows.append(('multi', multi))
    colmap['multi'] = {m: j for j, m in enumerate(multi)}

    arms = [(m + '_eeg') if (m + '_eeg') in mset else None for m in multi]
    extra = sorted(a for a in mset
                   if row_of(a) == 'arm' and a[:-4] not in set(multi))
    arms += extra                       # orphan arms keep their own column
    if any(arms):
        rows.append(('arm', arms))
    for key in ('eeg', 'fnirs'):
        r = [m for m in order if row_of(m) == key]
        if r:
            rows.append((key, r))
    return rows


def fmt_sci(v):
    """1.23e4 -> '$1.2\\\\times 10^{4}$'; small numbers -> plain."""
    if v < 1e3:
        return f"{v:g}"
    e = int(np.floor(np.log10(v)))
    return f"${v/10**e:.1f}\\times 10^{{{e}}}$"


def main():
    files = sorted(f for f in os.listdir(LOGS) if f.endswith('.log'))
    cells = {}                      # (model, prot) -> [filenames]
    for f in files:
        m = FNAME.match(f)
        if m:
            cells.setdefault((m.group('model'), m.group('prot')), []).append(f)
    models = model_order(sorted({md for md, _ in cells}))
    print(f"task={TASK}: {len(models)} models, {len(cells)} model x protocol cells")
    print("panel order:", ', '.join(disp(m) for m in models))

    curves = {}                     # (model, prot) -> dict of mean/se curves
    n_jobs, last_eps, best_f1 = {}, {}, {}
    anomalies = []
    for key, fl in sorted(cells.items()):
        mdl, prot = key
        pick = fl if len(fl) <= MAX_JOBS else \
               [fl[i] for i in np.unique(np.linspace(0, len(fl)-1, MAX_JOBS)
                                        .round().astype(int))]
        tr_arr = np.full((len(pick), MAX_EPOCH), np.nan)
        vl_arr = np.full((len(pick), MAX_EPOCH), np.nan)
        bests = []
        used, lasts = 0, []
        for i, f in enumerate(pick):
            ep, tr, vl, vf = parse_log(LOGS/f)
            if len(ep) < 2:
                anomalies.append(f"{f}: {len(ep)} epoch lines (skipped)")
                continue
            ep = np.asarray(ep); k = ep <= MAX_EPOCH
            ep, tr, vl, vf = (ep[k], np.asarray(tr)[k], np.asarray(vl)[k],
                              np.asarray(vf, dtype=float)[k])
            if not np.isfinite(tr).all() or not np.isfinite(vl).all():
                anomalies.append(f"{f}: non-finite loss (nan kept)")
            tr_arr[i, ep-1] = tr
            vl_arr[i, ep-1] = vl
            lasts.append(int(ep.max()))
            used += 1
            fin = np.isfinite(vl)
            if prot == 'P2' and fin.any():          # job's own best epoch
                vf_at_best = vf[np.nanargmin(np.where(fin, vl, np.inf))]
                if np.isfinite(vf_at_best):
                    bests.append(vf_at_best)
        if used == 0:
            continue
        if bests:
            best_f1.setdefault(mdl, []).extend(bests)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # all-nan cols
            n_ep = np.isfinite(tr_arr).sum(0).astype(float)
            se_tr = np.nanstd(tr_arr, 0, ddof=1)/np.sqrt(np.maximum(n_ep, 1))
            n_ev = np.isfinite(vl_arr).sum(0).astype(float)
            se_vl = np.nanstd(vl_arr, 0, ddof=1)/np.sqrt(np.maximum(n_ev, 1))
            curves[key] = {'train':    smooth(np.nanmean(tr_arr, axis=0)),
                           'train_se': np.where(n_ep >= 2, smooth(se_tr), np.nan),
                           'val':      smooth(np.nanmean(vl_arr, axis=0)),
                           'val_se':   np.where(n_ev >= 2, smooth(se_vl), np.nan)}
        n_jobs[key] = used
        last_eps[key] = float(np.median(lasts))
    best_p2 = {m: float(np.median(v)) for m, v in best_f1.items() if v}

    # ---- semantic trellis ---------------------------------------------------
    rows = build_rows(models)               # [(key, [model|None, ...]), ...]
    nrow = len(rows)
    ncol = max(len(r[1]) for r in rows)
    axof = {}                               # (r, c) -> Axes
    mdl_ax = {}                             # model -> Axes

    fig = plt.figure(figsize=(12.8, 6.4))
    gs = fig.add_gridspec(nrow, ncol)
    ref = None
    for r, (rkey, mlist) in enumerate(rows):
        for c in range(ncol):
            if c >= len(mlist) or mlist[c] is None:
                continue                    # empty trellis cell
            ax = fig.add_subplot(gs[r, c], sharex=ref)
            ref = ref or ax
            axof[(r, c)] = ax
            mdl_ax[mlist[c]] = ax

    x = np.arange(1, MAX_EPOCH+1)
    clip_peak_global = 0.0
    caps = {}                               # model -> winsorized y cap
    tail_score = {}                         # model -> late-epoch activity
    x_tail = int(round(TAIL_FRAC*MAX_EPOCH))

    for r, (rkey, mlist) in enumerate(rows):
        for c, mdl in enumerate(mlist):
            if mdl is None:
                continue
            ax = axof[(r, c)]
            prots = [p for p in PORDER if (mdl, p) in curves]

            # winsorized y cap: 1.12 x max over values <= CAP_MULT x initial
            init, pool = [], []
            for p in prots:
                for kind in ('train', 'val'):
                    cv = curves[(mdl, p)]
                    hi = cv[kind] + np.nan_to_num(cv[kind+'_se'], nan=0.0)
                    fin = np.isfinite(cv[kind])
                    if fin.any():
                        init.append(cv[kind][fin][0])
                    pool.append(hi[np.isfinite(hi)])
                    pool.append(cv[kind][fin])
            pool = np.concatenate([a for a in pool if a.size]) if pool \
                else np.array([1.0])
            b = np.nanmedian(init) if init else 1.0
            core = pool[pool <= CAP_MULT*b]
            cap = 1.12*(core.max() if core.size else np.nanmax(pool))
            caps[mdl] = cap
            clipped = []                    # (prot, kind, x_exit, peak)
            tscore = 0.0

            for p in prots:
                col = PCOL[p]; cv = curves[(mdl, p)]
                for kind, ls in (('train', '-'), ('val', '--')):
                    mu, se = cv[kind], cv[kind+'_se']
                    fin = np.isfinite(mu)
                    ax.plot(x[fin], mu[fin], ls, color=col, lw=1.15,
                            solid_capstyle='round')
                    band = fin & np.isfinite(se)
                    if band.any():
                        lo = np.clip(mu-se, 0.0, None)
                        hi = mu+se
                        ax.fill_between(x, lo, hi, where=band,
                                        interpolate=True, color=col,
                                        alpha=0.14, lw=0, zorder=1)
                    peak = np.nanmax(mu[fin]) if fin.any() else np.nan
                    if np.isfinite(peak) and peak > cap:
                        xo = x[fin][np.argmax(mu[fin] > cap)]
                        clipped.append((p, kind, xo, peak))
                    tail = mu[fin & (x >= x_tail)]
                    tail = tail[np.isfinite(tail)]
                    if tail.size > 2:       # late-window dispersion score
                        tscore += np.nanstd(np.clip(tail, 0, cap))/cap
                med = last_eps.get((mdl, p))
                if med is not None:      # median early-stop epoch tick
                    ax.plot([med], [0.0], transform=ax.get_xaxis_transform(),
                            marker='|', ms=5.5, mew=1.0, color=col,
                            clip_on=False, zorder=5)
            tail_score[mdl] = tscore
            ax.set_ylim(0, cap)
            for p, kind, xo, peak in clipped:   # off-scale caret at top edge
                clip_peak_global = max(clip_peak_global, peak)
                ax.plot([xo], [cap], marker='^', ms=4, mew=0,
                        color=PCOL[p], clip_on=False, zorder=6)
            if clipped:                    # one compact note per panel
                notes = {}
                for p, kind, xo, peak in clipped:
                    notes.setdefault(kind, []).append((p, peak))
                txt = []
                for kind, lst in notes.items():
                    ps = ','.join(p for p, _ in lst)
                    pk = max(v for _, v in lst)
                    txt.append(f"{ps} {kind}$\\rightarrow\\sim${fmt_sci(pk)}")
                ax.text(0.97, 0.93, '\n'.join(txt[:CLIP_ANNOT_MAX]),
                        transform=ax.transAxes, ha='right', va='top',
                        fontsize=5.6, color='#444444')
            if not prots:                # benchmarked but logs empty/missing
                ax.text(0.5, 0.5, 'no usable logs', transform=ax.transAxes,
                        ha='center', va='center', fontsize=7, color='#999999',
                        style='italic')
            if mdl in best_p2:           # median best-epoch val_f1 on P2
                ax.text(0.05, 0.06, f"best P2 = {best_p2[mdl]:.2f}",
                        transform=ax.transAxes, ha='left', va='bottom',
                        fontsize=6.2, fontweight='bold', color='#222222',
                        bbox=dict(fc='white', ec='none', alpha=0.65, pad=0.2))

            ax.set_title(disp(mdl), fontsize=8 if rkey == 'multi' else 7,
                         fontweight='bold', pad=2.5)
            ax.set_xlim(0, MAX_EPOCH)
            ax.set_xticks([0, 50, 100, 150, 200])
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.grid(axis='y', ls=':', lw=0.5, color='#cccccc', zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(length=2, pad=1)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            if c == 0:
                ax.set_ylabel('loss', fontsize=7.5)   # row-head panel only
            ax.tick_params(labelbottom=False)         # enabled per-column below

    # per-column bottom-most panel gets x tick labels + 'epoch'
    for c in range(ncol):
        lows = [r for r in range(nrow) if (r, c) in axof]
        if not lows:
            continue
        bot = axof[(max(lows), c)]
        bot.tick_params(labelbottom=True)
        bot.set_xlabel('epoch', fontsize=7.5)

    # ---- late-epoch zoom insets (CAAL Fig.11) --------------------------------
    # Inset goes in the least-occupied upper corner of the panel so it never
    # covers the curves it magnifies; the zoom window itself is bottom-right.
    W_IN, H_IN = 0.51, 0.44
    CORNERS = {'tr': (0.44, 0.52), 'tl': (0.04, 0.52)}

    def occupancy(mdl, x0, y0):
        """Fraction of finite curve points falling inside an axes-frac rect."""
        n_in = n_all = 0
        cap = caps[mdl]
        for p in PORDER:
            if (mdl, p) not in curves:
                continue
            for kind in ('train', 'val'):
                mu = curves[(mdl, p)][kind]
                fin = np.isfinite(mu)
                px, py = x[fin]/MAX_EPOCH, np.clip(mu[fin], 0, cap)/cap
                n_in += np.count_nonzero((px >= x0) & (px <= x0+W_IN) &
                                         (py >= y0) & (py <= y0+H_IN))
                n_all += px.size
        return n_in/max(n_all, 1)

    zoomed = []
    for mdl in sorted(tail_score, key=tail_score.get,
                      reverse=True)[:TAIL_ZOOM]:
        if tail_score[mdl] <= 0:
            continue
        ax = mdl_ax[mdl]
        prots = [p for p in PORDER if (mdl, p) in curves]
        corner = min(CORNERS, key=lambda k: (occupancy(mdl, *CORNERS[k]),
                                             k != 'tr'))
        axins = ax.inset_axes([*CORNERS[corner], W_IN, H_IN])
        lo_y, hi_y = np.inf, -np.inf
        for p in prots:
            cv = curves[(mdl, p)]
            for kind, ls in (('train', '-'), ('val', '--')):
                mu = cv[kind]
                sel = np.isfinite(mu) & (x >= x_tail)
                if sel.any():
                    axins.plot(x[sel], np.clip(mu[sel], 0, caps[mdl]), ls,
                               color=PCOL[p], lw=0.85)
                    lo_y = min(lo_y, np.nanmin(np.clip(mu[sel], 0, caps[mdl])))
                    hi_y = max(hi_y, np.nanmax(np.clip(mu[sel], 0, caps[mdl])))
        if not np.isfinite(lo_y):
            axins.remove()
            continue
        pad = max(0.06*(hi_y-lo_y), 0.01*caps[mdl])
        axins.set_xlim(x_tail, MAX_EPOCH)
        axins.set_ylim(max(0.0, lo_y-pad), hi_y+pad)
        axins.set_xticks([]); axins.set_yticks([])
        axins.set_facecolor('white')
        for s in axins.spines.values():
            s.set_visible(True); s.set_color('#222222'); s.set_linewidth(0.7)
        axins.text(0.96 if corner == 'tl' else 0.04, 0.05,
                   f'ep {x_tail}\u2013{MAX_EPOCH}',
                   transform=axins.transAxes, fontsize=5.2, color='#555555',
                   ha='right' if corner == 'tl' else 'left', va='bottom')
        try:                            # dashed leader to the zoomed region
            ind = ax.indicate_inset_zoom(axins, edgecolor='#555555',
                                         lw=0.6, alpha=0.9)
            conns = getattr(ind, 'connectors',   # mpl>=3.10: InsetIndicator
                            ind[1] if isinstance(ind, tuple) else None)
            for cn in (conns or []):
                if cn is not None:
                    cn.set(ls=':', lw=0.55, color='#777777')
        except Exception as e:          # cosmetic only; never fatal
            print('inset connector failed for', mdl, e)
        zoomed.append(mdl)

    # ---- legend: merged bottom-right block (end cells of the grid) ----------
    leg_cells = None
    for span in ((nrow-2, ncol-4), (nrow-1,)):   # prefer 2-row x 4-col block
        if len(span) == 2:
            r0, c0 = span
            if r0 >= 0 and c0 >= 0 and \
                    all((rr, cc) not in axof
                        for rr in range(r0, nrow) for cc in range(c0, ncol)):
                leg_cells = gs[r0:, c0:]
                break
        else:
            last = rows[-1][1]
            c0 = sum(1 for m in last if m is not None)
            if ncol - c0 >= 1:
                leg_cells = gs[nrow-1, c0:]
                break
    if leg_cells is None:                        # dense fallback: last cell
        leg_cells = gs[nrow-1, ncol-1]
    leg_ax = fig.add_subplot(leg_cells)
    leg_ax.axis('off')
    handles = [Line2D([0], [0], color=PCOL[p], lw=1.4, label=p)
               for p in PORDER if any((m, p) in curves for m in models)]
    handles += [Line2D([0], [0], color='k', lw=1.1, ls='-',  label='train'),
                Line2D([0], [0], color='k', lw=1.1, ls='--', label='val'),
                Patch(facecolor='#999999', alpha=0.35, lw=0,
                      label=r'$\pm$1 s.e.'),
                Line2D([0], [0], color='k', lw=0, marker='|', ms=6, mew=1.0,
                       label='median stop'),
                Line2D([0], [0], color='k', lw=0, marker='^', ms=4, mew=0,
                       label='off-scale')]
    leg_ax.legend(handles=handles, loc='center', fontsize=7.5, frameon=False,
                  title='protocol / curve', title_fontsize=8, ncol=2,
                  handlelength=1.6, labelspacing=0.9, columnspacing=1.2,
                  borderaxespad=0)

    fig.suptitle(f"Training dynamics on task {TASK} "
                 f"(solid = train, dashed = val; columns: model, rows: modality)",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=[0.082, 0.0, 1.0, 0.955], h_pad=0.9, w_pad=0.55)
    fig.canvas.draw()

    # ---- row bars + rotated labels + dashed separators (figure coords) ------
    # Left-margin strip is shared by [row label | colour bar | 'loss' ylabel |
    # tick labels | axis]; the bar sits left of each row-head panel's ylabel.
    for r, (rkey, mlist) in enumerate(rows):
        label, colr = ROW_STYLE[rkey]
        pos = [axof[(r, c)].get_position() for c in range(ncol)
               if (r, c) in axof]
        y0 = min(p.y0 for p in pos); y1 = max(p.y1 for p in pos)
        x0 = min(p.x0 for p in pos)
        bx = x0 - 0.040
        fig.patches.append(Rectangle((bx, y0), 0.010, y1-y0,
                                     transform=fig.transFigure,
                                     facecolor=colr, lw=0, zorder=2))
        fig.text(bx-0.012, (y0+y1)/2, label, rotation=90, va='center',
                 ha='center', fontsize=7.4, fontweight='bold', color=colr)
        if r > 0:                        # dashed rule between rows
            up = [axof[(r-1, c)].get_position() for c in range(ncol)
                  if (r-1, c) in axof]
            ysep = 0.5*(min(p.y0 for p in up) + y1)
            xr = max(p.x1 for p in up + pos)
            fig.lines.append(Line2D([x0, xr], [ysep, ysep],
                                    transform=fig.transFigure,
                                    ls=(0, (5, 4)), lw=0.6, color='#c9c9c9'))

    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(OUT/f"fig20_loss_curves.{ext}", dpi=300)
    print("wrote", OUT/"fig20_loss_curves.{pdf,svg,png}")

    # ---- report -------------------------------------------------------------
    print("\nrows:")
    for rkey, mlist in rows:
        print(f"  {rkey:6s}: " + ', '.join(disp(m) if m else '--'
                                            for m in mlist))
    print("\njobs parsed per cell (<= %d subsample):" % MAX_JOBS)
    for mdl in models:
        parts = [f"{p}:{n_jobs[(mdl,p)]}" for p in PORDER
                 if (mdl, p) in n_jobs]
        print(f"  {disp(mdl):20s} {' '.join(parts)}")
    missing = [k for k in cells if k not in curves]
    if missing:
        print("\ncells with no usable log:", [f"{m}/{p}" for m, p in missing])
    print("\npanel y-caps (winsorized):")
    print("  " + '  '.join(f"{disp(m)}={caps[m]:.2f}"
                          for m in models if m in caps))
    if best_p2:
        print("\nbest P2 (median val_f1 at best epoch):")
        print("  " + '  '.join(f"{disp(m)}={v:.3f}"
                              for m, v in sorted(best_p2.items())))
    if zoomed:
        print("\ntail-zoom insets:", ', '.join(disp(m) for m in zoomed))
    if clip_peak_global:
        print(f"\nclipped panels: peak off-scale mean loss = {clip_peak_global:.3g}")
    if anomalies:
        print(f"\nanomalies ({len(anomalies)}):")
        for a in anomalies[:20]:
            print("  ", a)
        if len(anomalies) > 20:
            print(f"   ... +{len(anomalies)-20} more")


if __name__ == '__main__':
    main()
