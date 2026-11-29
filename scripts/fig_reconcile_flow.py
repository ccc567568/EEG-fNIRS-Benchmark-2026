"""Reconciliation flow diagram: raw -> dedup -> admitted -> analysis universes (v2)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = '/mnt/d/EEG-fNIRS/figures/fig_reconcile_flow.pdf'

stages = [
    ('pre-audit implementation generations archived', '-15,194'),
    ('declared-invalid / configuration-suspect excluded', '-98'),
    ('within-host exact duplicates removed', '-15,404'),
    ('cross-host same-score duplicates removed', '-16,873'),
    ('cross-host divergent collisions adjudicated', '-8,613'),
    ('multi-record group residuals excluded', '-4,811'),
]

universes = [
    ('Stratum inventory', '2,692 strata', 'basis of all tables and figures'),
    ('RQ1 dual-reference', '189 dual-complete strata', 'dual-reference matrix + forest, tab:dual'),
    ('RQ1 own-EEG-arm pairs', '149 exactly paired strata', 'own-EEG matrix, tab:owneeg, tab:params'),
    ('RQ2 inflation cells', '178 paired cells (clock views excluded)', 'inflation stats, CD diagram, heatmaps'),
    ('E2 dose-response', '2,088 hash-verified pairs', 'tab:e2, dose-response figure'),
    ('E4 pairing shuffle', '30 split-matched contrasts', 'pairing-shuffle results'),
]

fig, ax = plt.subplots(figsize=(9.2, 6.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

C_RAW, C_LOSS, C_ADMIT, C_SUB, EDGE = '#DCE9F5', '#F5E3DC', '#C9E7D2', '#EFE7F5', '#444444'

def box(x, y, w, h, lines, fc, fs=7.4, weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec=EDGE, lw=0.9))
    ax.text(x + w / 2, y + h / 2, lines, ha='center', va='center', fontsize=fs, weight=weight)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=10,
                                 color=EDGE, lw=1.0, shrinkA=1, shrinkB=1))

# ---- left funnel ----
xL, wL = 0.3, 4.1
cx = xL + wL / 2
# raw box
box(xL, 8.75, wL, 0.7, 'RAW LEDGER\n242,229 lines, four execution hosts', C_RAW, fs=8.2, weight='bold')
y = 8.75
hh, gap = 0.5, 0.14
for label, delta in stages:
    arrow(cx, y, cx, y - gap)
    y = y - gap - hh
    box(xL + 0.35, y, wL - 0.7, hh, f'{label}   {delta}', C_LOSS, fs=7.3)
    y += hh  # arrow baseline for next step uses bottom of this box
    y -= hh
    y_next_bottom = y
    y = y  # keep
    # next arrow starts at bottom of this box
    arrow(cx, y, cx, y - gap) if False else None
    y = y - gap * 0  # no-op
    # move y to bottom of box for next iteration arrow start
    # (we handle arrows uniformly below)
    break

# simpler: redraw loop with explicit positions
ax.clear()
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

positions = []
y = 9.45
box(xL, y - 0.7, wL, 0.7, 'RAW LEDGER\n242,229 lines, four execution hosts', C_RAW, fs=8.2, weight='bold')
positions.append(('raw', y - 0.7, y))
y -= 0.7
for label, delta in stages:
    y -= gap
    box(xL + 0.35, y - hh, wL - 0.7, hh, f'{label}   {delta}', C_LOSS, fs=7.3)
    positions.append(('loss', y - hh, y))
    y -= hh
y -= gap + 0.06
box(xL, y - 0.78, wL, 0.78, 'ADMITTED FROZEN LEDGER\n181,236 unique records', C_ADMIT, fs=8.4, weight='bold')
positions.append(('admit', y - 0.78, y))

# funnel arrows between consecutive boxes
for i in range(len(positions) - 1):
    y1 = positions[i][1]
    y2 = positions[i + 1][2]
    arrow(cx, y1 - 0.01, cx, y2 + 0.01)

admit_top = positions[-1][2]
admit_bot = positions[-1][1]
admit_cy = (admit_top + admit_bot) / 2

# ---- right universes ----
xR, wR = 5.5, 4.2
ax.text(xR + wR / 2, 9.6, 'Analysis universes drawn from the frozen ledger',
        ha='center', fontsize=8.6, weight='bold')
yy = 9.28
uh, ugap = 0.86, 0.135
centers = []
for name, cnt, used in universes:
    box(xR, yy - uh, wR, uh, f'{name} --- {cnt}\n{used}', C_SUB, fs=7.2)
    centers.append(yy - uh / 2)
    yy -= (uh + ugap)

# distribution arrows: spine from admitted box right edge
spine_x = xL + wL + 0.42
arrow(xL + wL + 0.02, admit_cy, spine_x, admit_cy)
# vertical spine
top_c, bot_c = centers[0], centers[-1]
ax.plot([spine_x, spine_x], [min(admit_cy, bot_c), max(admit_cy, top_c)], color=EDGE, lw=1.0)
for cyc in centers:
    arrow(spine_x, cyc, xR - 0.04, cyc)

# footnote
ax.text(0.3, 0.16,
        'Every figure, table, and headline number in this paper is recomputed from the admitted frozen ledger; no analysis\n'
        'uses the raw or pre-admission universes. Declared-but-unrun cells enter no denominator.',
        fontsize=7.2, style='italic', color='#333333', va='bottom')

fig.savefig(OUT, dpi=300, facecolor='white', bbox_inches='tight')
fig.savefig(OUT.replace('.pdf', '.png'), dpi=300, facecolor='white', bbox_inches='tight')
print('saved', OUT)
