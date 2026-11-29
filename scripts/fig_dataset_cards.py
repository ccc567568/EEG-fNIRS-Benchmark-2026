"""EEG-Bench Fig.1-style dataset summary cards -> figures/fig21_dataset_cards.{pdf,svg,png}

One card per dataset family (datasetA, datasetB, ds007554, hefmi), each with
  (1) a navy header band: family name + italic source ref;
  (2) a montage schematic: EEG electrode + fNIRS channel positions drawn on a
      refined head top-view (ears, nose, anti-aliased markers). datasetA/B use
      the *exact* 16x16 grid coordinates and channel identities from the
      STA-Net to3d projection tables (src/models/channel_to_grid.py ==
      third_party official to3d.py). The ds007554 32-ch cap and 16-ch fNIRS
      probe, and the hefmi 32-ch cap and 90-ch high-density probe, are NOT
      recoverable from the processed npz (channel names are not stored; raw
      EDF/SNIRF live on the training server) so those two cards draw generic
      layouts tagged "schematic".
  (3) a compact stat strip (subjects / sessions / tasks, total windows,
      sampling) and a per-task majority-class bar list with subject /
      window / class counts merged into the row label.

Numbers are the frozen processed views, verified 2026-10 by direct npz scan
(/mnt/d/STA-Net_processed) and the 20261021_1200 snapshot result_rows.
Majority fraction = mean over snapshot rows of
class_metrics.test_class_counts max/total; tasks absent from the snapshot
(DS7 event tasks MA/MI/ACT/PASS) fall back to npz label balance, flagged "+".

Usage: python3 scripts/fig_dataset_cards.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (FancyBboxPatch, Circle, Polygon, Rectangle,
                                Arc, PathPatch)
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
SNAP = ROOT / 'data' / 'snapshots' / '20261109' / 'result_rows.jsonl'

NAVY, TEAL, ORANGE, GREEN = '#315E91', '#4aa3c7', '#e07b39', '#3a7d5c'
GREY = '#555555'
INK = '#2f2f2f'          # head-outline ink
TRACK = '#ececec'        # maj-bar track
DS7_TINT = '#fdf1e4'     # imbalance highlight wash

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'text.usetex': False, 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'axes.unicode_minus': False, 'savefig.facecolor': 'white'})

# ---------------------------------------------------------------- montages
# 16x16 grid coords, (row, col); row 0 = nasion/front, col 0 = subject left.
# Names + coords verbatim from STA-Net channel_to_grid.py / to3d_official.py.
EEG30 = dict(zip(
    ['F7', 'AFF5h', 'F3', 'AFp1', 'AFp2', 'AFF6h', 'F4', 'F8', 'AFF1h', 'AFF2h',
     'Cz', 'Pz', 'FCC5h', 'FCC3h', 'CCP5h', 'CCP3h', 'T7', 'P7', 'P3', 'PPO1h',
     'POO1', 'POO2', 'PPO2h', 'P4', 'FCC4h', 'FCC6h', 'CCP4h', 'CCP6h', 'P8', 'T8'],
    [[4, 1], [2, 5], [4, 4], [1, 6], [1, 10], [2, 11], [4, 12], [4, 15], [2, 7],
     [2, 9], [7, 8], [11, 8], [6, 2], [6, 4], [8, 2], [8, 4], [7, 1], [11, 2],
     [11, 5], [12, 6], [13, 6], [13, 10], [12, 10], [11, 11], [6, 12], [6, 14],
     [8, 12], [8, 14], [11, 14], [7, 15]]))

EEG28 = dict(zip(
    ['Fp1', 'AFF5h', 'AFz', 'F1', 'FC5', 'FC1', 'T7', 'C3', 'Cz', 'CP5', 'CP1',
     'P7', 'P3', 'Pz', 'POz', 'O1', 'Fp2', 'AFF6h', 'F2', 'FC2', 'FC6', 'C4',
     'T8', 'CP2', 'CP6', 'P4', 'P8', 'O2'],
    [[0, 6], [2, 5], [2, 8], [3, 7], [5, 2], [5, 6], [7, 1], [7, 4], [7, 8],
     [9, 2], [9, 6], [11, 2], [11, 5], [11, 8], [13, 8], [14, 6], [0, 10],
     [2, 11], [3, 9], [5, 10], [5, 14], [7, 12], [7, 15], [9, 10], [9, 14],
     [11, 11], [11, 14], [14, 10]]))

FNIRS36 = dict(zip(
    ['AF7', 'AFF5', 'AFp7', 'AF5h', 'AFp3', 'AFF3h', 'AF1', 'AFFz', 'AFpz',
     'AF2', 'AFp4', 'FCC3', 'C3h', 'C5h', 'CCP3', 'CPP3', 'P3h', 'P5h', 'PPO3',
     'AFF4h', 'AF6h', 'AFF6', 'AFp8', 'AF8', 'FCC4', 'C6h', 'C4h', 'CCP4',
     'CPP4', 'P6h', 'P4h', 'PPO4', 'PPOz', 'PO1', 'PO2', 'POOz'],
    [[2, 4], [3, 4], [1, 5], [2, 5], [1, 7], [3, 6], [2, 7], [3, 8], [1, 8],
     [2, 9], [1, 9], [6, 4], [7, 5], [7, 3], [8, 4], [10, 5], [11, 6], [11, 4],
     [12, 5], [3, 10], [2, 11], [3, 12], [1, 11], [2, 12], [6, 12], [7, 13],
     [7, 11], [8, 12], [10, 11], [11, 12], [11, 10], [12, 11], [12, 8], [13, 7],
     [13, 9], [14, 8]]))

# --- schematic layouts (positions invented; tagged on the card) -------------
# generic 32-ch 10-20 cap:  Fp row | F | FC | C | CP | P | O   (32 pts)
_E32 = (['Fp1', 'Fp2'] +
        ['F7', 'F3', 'Fz', 'F4', 'F8'] +
        ['FT9', 'FC5', 'FC1', 'FC2', 'FC6', 'FT10'] +
        ['T7', 'C3', 'Cz', 'C4', 'T8'] +
        ['TP9', 'CP5', 'CP1', 'CPz', 'CP2', 'CP6', 'TP10'] +
        ['P7', 'P3', 'Pz', 'P4', 'P8'] +
        ['O1', 'O2'])
_E32C = ([[0.8, 6.0], [0.8, 10.0]] +
         [[2.4, 1.7], [2.8, 4.6], [2.6, 8.0], [2.8, 11.4], [2.4, 14.3]] +
         [[5.0, 0.9], [4.7, 2.7], [4.8, 5.8], [4.8, 10.2], [4.7, 13.3], [5.0, 15.1]] +
         [[7.6, 0.9], [7.6, 4.0], [7.6, 8.0], [7.6, 12.0], [7.6, 15.1]] +
         [[10.2, 0.9], [10.5, 2.7], [10.4, 5.8], [10.4, 8.0], [10.4, 10.2],
          [10.5, 13.3], [10.2, 15.1]] +
         [[12.6, 2.2], [12.8, 5.2], [12.8, 8.0], [12.8, 10.8], [12.6, 13.8]] +
         [[14.6, 6.2], [14.6, 9.8]])
EEG32_SCHEM = dict(zip(_E32, _E32C))

# ds007554 16-ch fNIRS: generic bilateral frontal-central probe (schematic)
FNIRS16_SCHEM = {f'S{i}': c for i, c in enumerate(
    [[r, c] for r in (6.0, 7.4, 8.8) for c in (3.0, 4.4, 5.8)][:8] +
    [[r, c] for r in (6.0, 7.4, 8.8) for c in (10.2, 11.6, 13.0)][:8], 1)}

# hefmi 90-ch high-density probe: dense bilateral sensorimotor pad (schematic)
_c = np.linspace(1.6, 6.4, 5); _r = np.linspace(3.6, 12.4, 9)
_left = [[r, c] for r in _r for c in _c]
_right = [[r, 16.0 - c] for r in _r for c in _c]
FNIRS90_SCHEM = {f'ch{i}': xy for i, xy in enumerate(_left + _right)}


def grid_xy(rc):
    """(row, col) on the 16x16 scheme -> head-plot coords (front = +y)."""
    r, c = rc
    return (c - 8.0) / 8.6, (8.0 - r) / 8.6


def draw_montage(ax, eeg_map, fnirs_map, eeg_s=30, fnirs_s=22):
    """Refined top-view head: smooth outline, ears, nose, larger markers."""
    ax.set_xlim(-1.24, 1.24)
    ax.set_ylim(-1.26, 1.34)
    ax.set_aspect('equal')
    ax.axis('off')
    # head disc
    ax.add_patch(Circle((0, 0), 1.0, fill=True, facecolor='#fcfcfd',
                        edgecolor=INK, lw=1.1, zorder=1))
    # ears: half-ellipses bulging out at the sides (white underlay hides seam)
    for sgn, t1, t2 in ((-1, 90, 270), (1, -90, 90)):
        for w, col, z in ((4.2, 'white', 1.9), (1.1, INK, 2.0)):
            ax.add_patch(Arc((sgn * 0.99, 0.0), 0.20, 0.34, theta1=t1,
                             theta2=t2, lw=w, color=col, zorder=z))
    # nose: filled wedge so the scalp line is hidden under its base
    ax.add_patch(Polygon([(-0.09, 0.972), (0.09, 0.972), (0.0, 1.165)],
                         closed=True, facecolor='#fcfcfd', edgecolor=INK,
                         lw=1.1, joinstyle='round', zorder=3))
    ex, ey = zip(*[grid_xy(v) for v in eeg_map.values()])
    fx, fy = zip(*[grid_xy(v) for v in fnirs_map.values()])
    ax.scatter(fx, fy, s=fnirs_s, marker='s', c=TEAL, alpha=0.92,
               edgecolors='white', linewidths=0.3, zorder=4)
    ax.scatter(ex, ey, s=eeg_s, marker='o', c=NAVY, alpha=0.95,
               edgecolors='white', linewidths=0.4, zorder=5)


# ---------------------------------------------------------------- stats
def snapshot_majority():
    """task -> mean over snapshot rows of max(test_class_counts)/sum."""
    acc = {}
    try:
        with open(SNAP, encoding='utf-8') as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                cc = ((r.get('class_metrics') or {}).get('test_class_counts'))
                if not cc:
                    continue
                acc.setdefault(r.get('task'), []).append(max(cc) / sum(cc))
    except OSError:
        pass
    return {t: float(np.mean(v)) for t, v in acc.items()}


# embedded fallbacks: npz label balance + snapshot-derived means (verified)
NPZ_MAJ = {'MA': .500, 'MI': .500, 'WG': .500, 'NBACK': .333, 'DSR': .700,
           'DS7_NBACK': .850, 'DS7_NBMA': .751, 'DS7_FULL': .761,
           'DS7_MA': .944, 'DS7_MI': .818, 'DS7_ACT': .810, 'DS7_PASS': .811,
           'HEFMI_N': .500, 'HEFMI_P': .500}
SNAP_MAJ_FALLBACK = {'MA': .507, 'MI': .508, 'WG': .509, 'NBACK': .350,
                     'DSR': .700, 'DS7_NBACK': .855, 'DS7_NBMA': .752,
                     'DS7_FULL': .759, 'HEFMI_N': .507, 'HEFMI_P': .510}

CARDS = [
    dict(title="datasetA", src="Shin '17 (hybrid BCI)",
         line2="29 subjects · 3 sessions* · 2 tasks",
         eeg=EEG30, fnirs=FNIRS36, eeg_schem=False, fnirs_schem=False,
         ch="30 EEG · 36 fNIRS", eeg_s=34, fnirs_s=22,
         tasks=[('MA', 'MA', 29, 17400, 2), ('MI', 'MI', 29, 17400, 2)],
         spec="EEG −1…+2 s @200 Hz · fNIRS 11×3 s @10 Hz",
         total="34.8k windows"),
    dict(title="datasetB", src="Shin '18 (cognitive)",
         line2="26 subjects · 3 sessions* · 3 tasks",
         eeg=EEG28, fnirs=FNIRS36, eeg_schem=False, fnirs_schem=False,
         ch="28 EEG · 36 fNIRS", eeg_s=36, fnirs_s=22,
         tasks=[('WG', 'WG', 26, 15600, 2), ('N-back', 'NBACK', 26, 14040, 3),
                ('DSR', 'DSR', 26, 9360, 2)],
         spec="EEG −1…+2 s @200 Hz · fNIRS 11×3 s @10 Hz",
         total="39.0k windows"),
    dict(title="ds007554", src="CMx7-MM (OpenNeuro)",
         line2="24–30 subjects · ≤3 sessions · 7 tasks",
         eeg=EEG32_SCHEM, fnirs=FNIRS16_SCHEM, eeg_schem=True, fnirs_schem=True,
         ch="32 EEG · 16 fNIRS · schematic", eeg_s=28, fnirs_s=18,
         tasks=[('n-back', 'DS7_NBACK', 30, 9550, 2),
                ('nb-ma', 'DS7_NBMA', 28, 4918, 2),
                ('full', 'DS7_FULL', 28, 5186, 2),
                ('MA', 'DS7_MA', 28, 5423, 2),
                ('MI', 'DS7_MI', 30, 1826, 2),
                ('act-mot', 'DS7_ACT', 27, 1407, 2),
                ('pass-mot', 'DS7_PASS', 24, 1082, 2)],
         spec="EEG −1…+2 s @200 Hz (250 Hz→200) · fNIRS 11×3 s @10 Hz",
         total="29.4k windows"),
    dict(title="hefmi", src="HEFMI-ICH (figshare)",
         line2="17+19 subjects · 2–3 sessions · 2 tasks",
         eeg=EEG32_SCHEM, fnirs=FNIRS90_SCHEM, eeg_schem=True, fnirs_schem=True,
         ch="32 EEG · 90 fNIRS (high-density) · schematic", eeg_s=30, fnirs_s=8,
         tasks=[('Normals', 'HEFMI_N', 17, 4500, 2),
                ('Patients', 'HEFMI_P', 19, 4230, 2)],
         spec="EEG 600 smp @256 Hz · fNIRS 11×3 s @11 Hz",
         total="8.7k windows"),
]

maj_snap = snapshot_majority() or SNAP_MAJ_FALLBACK

# ---------------------------------------------------------------- layout
W_IN, H_IN = 10.5, 4.5
fig = plt.figure(figsize=(W_IN, H_IN))
MARG_L, MARG_R, TOP, BOT, GAP = 0.012, 0.012, 0.984, 0.118, 0.014
CW = (1 - MARG_L - MARG_R - 3 * GAP) / 4          # card width, fig fraction
CH = TOP - BOT                                   # card height, fig fraction
CARD_AR = (CW * W_IN) / (CH * H_IN)              # card width / card height


def kfmt(n):
    return f'{n / 1000:.1f}k' if n >= 1000 else str(n)


def header_band(ax, x0, x1, yb, yt, r=0.020):
    """Rounded-top navy band (square bottom corners) via a path patch."""
    verts = [(x0, yb), (x0, yt - r), (x0, yt), (x0 + r, yt), (x1 - r, yt),
             (x1, yt), (x1, yt - r), (x1, yb), (x0, yb)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
             MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
             MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), fc=NAVY, ec='none',
                           zorder=1))


for i, card in enumerate(CARDS):
    x0 = MARG_L + i * (CW + GAP)
    ax = fig.add_axes([x0, BOT, CW, CH])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.add_patch(FancyBboxPatch((0.006, 0.006), 0.988, 0.988,
                                boxstyle='round,pad=0.004,rounding_size=0.016',
                                fc='white', ec='#b9c4cf', lw=0.9, zorder=0))

    # ---- header band -----------------------------------------------------
    BAND_B, BAND_T = 0.928, 0.994
    header_band(ax, 0.006, 0.994, BAND_B, BAND_T)
    ymid = (BAND_B + BAND_T) / 2
    ax.text(0.050, ymid, card['title'], fontsize=12.5, fontweight='bold',
            color='white', ha='left', va='center', zorder=3)
    ax.text(0.950, ymid, card['src'], fontsize=7.0, color='#cfdded',
            ha='right', va='center', style='italic', zorder=3)

    # ---- vertical budget --------------------------------------------------
    # montage sized for a snug fit; if the width cap leaves slack, spread it
    # across the row spacing (sparse cards), a small bottom pad, then the
    # fixed gaps so the card fills evenly instead of bottom-loading.
    n = len(card['tasks'])
    step = 0.045 if n <= 5 else 0.037
    FIXED = 0.010 + 0.030 + 0.026 + 0.048 + 0.043 + 0.022 + 0.024 + 0.048
    M_TOP = 0.912                                  # montage top (card frac)
    y0_need = 0.034 + (n - 1) * step               # first-row y for snug fit
    mbot_need = y0_need + FIXED
    mw_card = np.clip((M_TOP - mbot_need) / CARD_AR, 0.55, 0.74)
    mh_card = mw_card * CARD_AR
    slack = max(0.0, (M_TOP - mh_card) - mbot_need)   # leftover to spread
    # slack allocation: rows first (wider spacing on sparse cards), a modest
    # extra bottom pad, the rest back into the gaps between elements
    s_rows = min(0.5 * slack, max(0, n - 1) * (0.075 - step))
    step = step + s_rows / max(n - 1, 1)
    s_bot = min(0.5 * (slack - s_rows) + 0.10 * slack, 0.10)
    s_gap = slack - s_rows - s_bot
    g = dict(cap=0.010 + 0.15 * s_gap, s1=0.026 + 0.15 * s_gap,
             s12=0.041 + 0.20 * s_gap, s23=0.037 + 0.15 * s_gap,
             div=0.022 + 0.15 * s_gap, hdr=0.024 + 0.10 * s_gap,
             y0=0.048 + 0.10 * s_gap)

    # ---- montage inset ----------------------------------------------------
    mw_fig = mw_card * CW
    axm = fig.add_axes([x0 + (CW - mw_fig) / 2, BOT + (M_TOP - mh_card) * CH,
                        mw_fig, mh_card * CH])
    draw_montage(axm, card['eeg'], card['fnirs'],
                 eeg_s=card['eeg_s'], fnirs_s=card['fnirs_s'])

    # ---- caption + stat strip ---------------------------------------------
    cap_y = M_TOP - mh_card - g['cap']
    ax.text(0.5, cap_y, card['ch'], fontsize=7.4, ha='center', va='top',
            color=GREY)
    s1 = cap_y - 0.030 - g['s1']
    s2 = s1 - g['s12']
    s3 = s2 - g['s23']
    ax.text(0.5, s1, card['line2'], fontsize=8.6, color='#1c1c1c',
            ha='center', va='center', fontweight='bold')
    ax.text(0.5, s2, card['total'], fontsize=10.6, color=NAVY,
            ha='center', va='center', fontweight='bold')
    ax.text(0.5, s3, card['spec'], fontsize=6.8, color=GREY,
            ha='center', va='center')

    # ---- divider + section header ------------------------------------------
    div_y = s3 - g['div']
    ax.plot([0.055, 0.945], [div_y, div_y], color='#dfe4ea', lw=0.7,
            clip_on=False)
    hdr_y = div_y - g['hdr']
    ax.text(0.055, hdr_y, 'per-task majority-class fraction', fontsize=6.9,
            color=GREY, va='center')
    imbalanced = card['title'] == 'ds007554'
    ax.text(0.945, hdr_y, 'all ≥ .75' if imbalanced else 'maj',
            fontsize=7.0, color=ORANGE if imbalanced else GREY,
            va='center', ha='right',
            fontweight='bold' if imbalanced else 'normal')

    # ---- task rows ----------------------------------------------------------
    y0 = hdr_y - g['y0']
    y_last = y0 - (n - 1) * step
    if imbalanced:                       # soft wash behind the whole list
        ax.add_patch(FancyBboxPatch(
            (0.032, y_last - 0.024), 0.936, (hdr_y - 0.016) - (y_last - 0.024),
            boxstyle='round,pad=0.002,rounding_size=0.010',
            fc=DS7_TINT, ec='none', zorder=0.5))
    for k, (lbl, key, nsub, nwin, ncls) in enumerate(card['tasks']):
        ty = y0 - k * step
        maj = maj_snap.get(key, NPZ_MAJ[key])
        tag = '' if key in maj_snap else '$^+$'
        ax.text(0.055, ty, lbl, fontsize=8.2, color='#20303f', va='center',
                fontweight='bold')
        ax.text(0.610, ty, f'{nsub} subj · {kfmt(nwin)} win · {ncls} cls',
                fontsize=6.4, color='#6a6a6a', va='center', ha='right')
        bx0, bx1, bh = 0.635, 0.868, 0.0165
        ax.add_patch(Rectangle((bx0, ty - bh / 2), bx1 - bx0, bh,
                               fc=TRACK, ec='none', zorder=1))
        col = ORANGE if maj > 0.60 else GREEN
        ax.add_patch(Rectangle((bx0, ty - bh / 2), (bx1 - bx0) * maj, bh,
                               fc=col, ec='none', zorder=2))
        ax.text(0.878, ty, f'{maj:.2f}{tag}', fontsize=7.3, color=col,
                va='center', ha='left', fontweight='bold')

# ---------------------------------------------------------------- footer
fig.text(0.420, 0.066, '●', fontsize=7.8, color=NAVY, ha='left', va='center')
fig.text(0.432, 0.066, 'EEG electrode', fontsize=7.8, color='#222222',
         ha='left', va='center')
fig.text(0.503, 0.066, '■', fontsize=7.8, color=TEAL, ha='left', va='center')
fig.text(0.514, 0.066, 'fNIRS channel', fontsize=7.8, color='#222222',
         ha='left', va='center')
fig.text(0.5, 0.026,
         'maj = majority-class fraction (snapshot);   '
         '$^+$ npz label balance — no benchmark rows;   '
         '* sessions inferred (datasetA/WG);   ds007554/hefmi montages schematic.',
         ha='center', fontsize=6.6, color=GREY)

stem = OUT / 'fig21_dataset_cards'
for ext, kw in (('pdf', {}), ('svg', {}), ('png', {'dpi': 300})):
    fig.savefig(f'{stem}.{ext}', facecolor='white', **kw)
print('wrote', stem, '{pdf,svg,png}')
