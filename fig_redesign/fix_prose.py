import io
p = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = io.open(p, encoding='utf-8').read()

old_prose = ("The same records can be viewed as one profile per model instead of one leaderboard: "
"Figure~\\ref{fig:profiles} panels eight candidates on shared axes in the style of EEG-Arena's Fig.~8. "
"Three features recur in the populated panels: (i) compressed Performance vertices (dims 1--2) against "
"a Diagnostic arc that discriminates sharply---HE-M2NN and LateVote reach the highest P3 vertex, while "
"CrossAttn and STA-Net show the highest retention ratio (their window-mixed P1 was less inflated to begin "
"with); (ii) where dual references exist, a large dim-4 vertex against a near-flat dim-5 vertex---across "
"the four baseline candidates the mean paired gain over the EEG reference spans $-11.4$ to $+13.2$ "
"percentage points by task (positive on MA and the HEFMI tasks, negative on MI and the datasetB strata), "
"while the mean over fNIRS stays within $-1.1$ to $+0.6$ points on the strata where the fNIRS reference "
"remains informative; and (iii) Reliability separates cleanly from performance: AttnFusion pairs the best "
"P2 vertex with strong non-degeneracy, whereas TAFN's collapsed ND vertex (0.54) is the visible "
"exception---high honest-regime scores do not require degenerate predictions, and constant output alone "
"does not explain the honest-regime gap.")

new_prose = ("The same records can be viewed as one profile per model instead of one leaderboard: "
"Figure~\\ref{fig:profiles} arranges eight representative candidates as rows against shared evidence "
"columns (P2/P3 level, P2/P1 retention, dual-reference gains, E4 sensitivity, non-degenerate rate, "
"coverage), every populated cell carrying its observed value. Three features recur: (i) compressed "
"P2/P3 columns against retention values that discriminate sharply---HE-M2NN and LateVote reach the "
"highest P3 entries, while CrossAttn and STA-Net show the highest retention ratio (their window-mixed "
"P1 was less inflated to begin with); (ii) where dual references exist, a large EEG-reference gain "
"column against a near-flat fNIRS-reference column---across the four baseline candidates the mean paired "
"gain over the EEG reference spans $-11.4$ to $+13.2$ percentage points by task (positive on MA and the "
"HEFMI tasks, negative on MI and the datasetB strata), while the mean over fNIRS stays within $-1.1$ to "
"$+0.6$ points on the strata where the fNIRS reference remains informative; and (iii) reliability "
"separates cleanly from performance: AttnFusion pairs the best P2 entry with strong non-degeneracy, "
"whereas TAFN's low ND entry (0.54) is the visible exception---high honest-regime scores do not require "
"degenerate predictions, and constant output alone does not explain the honest-regime gap.")

assert old_prose in src, 'prose anchor missing'
src = src.replace(old_prose, new_prose)

old_cap = 'AttnFusion$\\times\\_N, P3)'
new_cap = 'AttnFusion$\\times$HEFMI\\_N, P3)'
assert old_cap in src, 'cap frag missing'
src = src.replace(old_cap, new_cap)

io.open(p, 'w', encoding='utf-8', newline='\n').write(src)
chk = io.open(p, encoding='utf-8').read()
print('verify prose:', 'arranges eight representative candidates' in chk)
print('verify cap:', 'AttnFusion$\\times$HEFMI' in chk)
print('no leftover vertices:', 'P3 vertex' not in chk)
