"""Final-form rewrite, part 3: RQ2 inflation + E2 mechanism + CAAL precision + insert tables."""
from pathlib import Path

P = Path('/mnt/d/EEG-fNIRS/manuscript/main.tex')
src = P.read_bytes().decode('utf-8')

def rep(old, new, count=1):
    global src
    assert old in src, 'ANCHOR MISSING: ' + old[:100]
    src = src.replace(old, new, count)

# ---- A. insert tab:params + tab:owneeg right after the own-EEG paragraph (before \paragraph{Seed variance)
tab_params = Path('/mnt/d/EEG-fNIRS/manuscript/tab_params_insert.tex').read_text(encoding='utf-8')
tab_owneeg = Path('/mnt/d/EEG-fNIRS/manuscript/tab_owneeg_insert.tex').read_text(encoding='utf-8')
anchor = '\\paragraph{Seed variance dwarfs the effect sizes being claimed.}'
assert anchor in src
src = src.replace(anchor, tab_owneeg + '\n\n' + tab_params + '\n\n' + anchor, 1)

# ---- B. seed variance paragraph: add CI + harmonise
old_b_start = '\\paragraph{Seed variance dwarfs the effect sizes being claimed.}'
old_b_end = 'Multi-seed evaluation with paired tests is not a refinement but a minimum requirement for claims of this magnitude.'
i0 = src.index(old_b_start)
i1 = src.index(old_b_end) + len(old_b_end)
new_b = r"""\paragraph{Seed variance is not negligible at the claimed effect sizes.} Decomposing macro-F1 variance across the model$\times$task$\times$protocol cells with three seeds (42/43/44) identifies the random seed as the largest within-cell variance component: median shares 43\% (seed), 36\% (subject), 20\% (fold) in P2. These shares are estimated from only three seeds per cell and are themselves noisy; we therefore report the frozen-ledger variance magnitude instead of the share decomposition: the mean between-seed variance across the 6{,}667 three-seed P2 cells is $3.2{\times}10^{-3}$ in macro-F1$^2$ units (bootstrap 95\% CI $[3.0, 3.3]{\times}10^{-3}$), corresponding to a typical seed-to-seed spread of ${\approx}$1.7pp in a cell's mean score (P90 5.5pp). Since the fusion gains measured in this benchmark are mostly within $\pm$5pp, single-seed fusion improvements---the reporting convention of nearly all surveyed papers---are consistent with seed noise alone. Multi-seed evaluation with paired tests is a minimum requirement, not a refinement."""
src = src[:i0] + new_b + src[i1:]

# ---- C. RQ2 intro + paired intersection -> frozen numbers
old_c_start = 'The protocol axis alone separates the two regimes of the literature survey'
old_c_end = 'and the ongoing gap-fill batch extends the participant-paired version of this contrast.'
i0 = src.index(old_c_start)
i1 = src.index(old_c_end) + len(old_c_end)
new_c = r"""The protocol axis alone separates the two regimes of the literature survey in Figure~\ref{fig:survey}. On the frozen ledger the pattern repeats within each candidate, and pairing by modality arm separates the evaluation pipeline's inflation from the data's own difficulty. \textbf{Primary analysis (clock-solvable views excluded).} Across the 178 model$\times$task cells in which the fusion arm and its identical-architecture EEG arm are both observed under both P1 and P2---excluding the four clock-solvable ds007554 views throughout---the median P1$-$P2 macro-F1 gap is $+13.4$pp for fusion arms against $+3.5$pp for the matched EEG arms. The per-cell difference-in-gaps medians $+5.4$pp (mean $+9.0$pp), is positive in 122 of 178 cells (Wilcoxon signed-rank $p = 2.0{\times}10^{-14}$), and a cluster bootstrap over tasks---which does not assume cell independence---places the mean difference-in-gaps at $+9.0$pp with 95\% CI $[+3.5, +13.9]$. A participant-level recomputation (4{,}067 participant$\times$cell paired differences, each participant equally weighted) gives the same direction: mean $+8.8$pp, cluster CI $[+3.5, +13.4]$. \textbf{Sensitivity (full inclusion).} Including the clock-solvable views enlarges the intersection to 210 cells and strengthens every figure (median difference-in-gaps $+7.7$pp, 150/210 positive, $p = 1.2{\times}10^{-19}$); the primary exclusion is therefore conservative. Two qualifications remain. First, the P1$-$P2 contrast changes the test unit together with the training pool, so each gap mixes leakage with session drift and test-set difficulty; the dose--response experiment below isolates training-side dependency at fixed test instances and confirms the direction causally. Second, although the pairing unit is now participant-level within cells, cells remain the inferential unit across the matrix, and single-seed cells (a minority, flagged per row in the released table) contribute with reduced weight of evidence."""
src = src[:i0] + new_c + src[i1:]

# ---- D. E2 own-EEG dose-response: complete 4-model rewrite with mechanism precision
old_d_start = 'The missing causal control---the same injection applied to the identical-architecture EEG arm'
anchor_end_d = 'the realized-contamination rescaling above applies to both arms symmetrically.'
i0 = src.index(old_d_start)
# find the end of the caal sentence/paragraph: search forward for the first occurrence of anchor_end_d after i0
j = src.index(anchor_end_d, i0) + len(anchor_end_d)
new_d = r"""The causal control---the same injection applied to the identical-architecture EEG arm on \emph{the same test instances}---now covers four architectures on two tasks. The injection mechanism is precise, and we state it exactly because it is the experiment's load-bearing element: within each participant, a stratified subset of trials is held out, and each held trial's windows are split half/half into a \emph{fixed} test set and a contamination pool; the training set then receives a nested fraction of that pool at nominal rate $\rho$---windows of the very trials whose other halves constitute the test set. The test instances, the validation set, the per-class training counts, and the total training-set size are identical across $\rho$; the only thing that changes is how much same-trial overlap the training pool carries (realized contamination 0.000/0.150/0.350 of training windows at nominal $\rho = 0/0.3/0.7$). This is not feature-level noise injection and not a label manipulation: it is a controlled dose of exactly the structure that window-mixed evaluation creates unintentionally---autocorrelated, same-trial segments of test trials present in training. A model that exploits it can legitimately score higher on the held-out test windows of those same trials, and the session isolation of the test set is never broken.

Across 2{,}088 multimodal/own-EEG case pairs with per-case split-hash equality (29 participants $\times$ 3 seeds per cell, every hash verified), the three window-level fusion recipes respond to the injected dependency an order of magnitude faster than their own EEG arms, while the channels-input CAAL-v2 responds weakly or not at all (Figure~\ref{fig:e2owneeg}, Table~\ref{tab:e2}). Raising nominal $\rho$ from 0 to 0.7 lifts the multimodal slope by $+20.4$ to $+27.3$pp across the six window-level cells against only $+0.9$ to $+3.5$pp for the matched EEG arms; the participant-paired slope difference is $+16.9$ to $+25.3$pp per cell with 95\% bootstrap intervals excluding zero throughout (wilcoxon $p \le 7.5{\times}10^{-9}$, $n = 29$ participants pooled over seeds). On MA, AttnFusion inflates $0.733{\to}0.954$ ($+22.2$pp) against $+2.0$pp for its EEG arm; on MI, CrossAttn-v2 inflates $+25.2$pp against $+0.9$pp. These ratios cover three window-level recipes on two tasks---six cells---and we report them as such, not as a property of fusion architectures in general. CAAL-v2 is the contrasting case: its slope difference is an order of magnitude smaller (MA $+4.3$pp, CI $[+1.3, +7.5]$; MI $+2.4$pp, CI $[-1.0, +6.0]$), statistically detectable only on MA and indistinguishable from zero on MI, yet not formally equivalent to zero in either task under a TOST test at a $\pm$5pp margin---the correct statement is that CAAL-v2 is \emph{an order of magnitude less sensitive}, not provably immune. Because the injection reaches CAAL-v2 bit-identically (realized contamination 0.000/0.150/0.350, verified window-by-window against the window-level recipes), the dose--response curve is a diagnostic of which fusion structures conduct same-trial dependency into the test score: window-level concatenation and attention pass it almost unattenuated, while CAAL-v2's representation-level selective-scan fusion attenuates it by an order of magnitude. Two implications follow. First, the excess inflation of fusion evaluations is not a passive property of the data---the EEG arm of the same architecture, exposed to the same corrupted training pool, barely responds. Second, the clean baseline is honest about the benefit: at $\rho{=}0$ the fusion advantage on MA is small and mostly non-significant (e.g.\ AttnFusion $+2.7$pp, $p = 0.20$ participant-level), far below what the injected condition produces---the large fusion gains that window-mixed evaluations report are, in substantial part, artefacts of the dependency they inject."""
src = src[:i0] + new_d + src[j:]

# remove the now-duplicated leftover caal sentence if it follows
leftover_start = 'A fourth configuration discriminates the mechanism.'
if leftover_start in src:
    k0 = src.index(leftover_start)
    # find end of that paragraph (up to the draftfigure or blank-line before it)
    k1 = src.index('\\draftfigure{fig_e2_owneeg_matrix', k0)
    src = src[:k0] + src[k1:]

# ---- E. E2 figure caption: now genuinely 4-model
old_cap_start = '\\draftfigure{fig_e2_owneeg_matrix.pdf}{Own-EEG-arm dose--response matrix'
i0 = src.index(old_cap_start)
i1 = src.index('\\label{fig:e2owneeg}', i0)
new_cap = r"""\draftfigure{fig_e2_owneeg_matrix.pdf}{Own-EEG-arm dose--response matrix (\texttt{scripts/fig\_e2\_4model\_matrix.py} on \texttt{docs/e2\_\allowbreak owneeg\_\allowbreak doseresponse.csv}): multimodal (solid) versus identical-architecture own-EEG (dashed) mean macro-F1 across nominal $\rho$, bands = 95\% CI over the 87 paired subject--seed observations per cell. The three window-level recipes show steep multimodal slopes against near-flat EEG arms ($\Delta$slope annotated per panel); CAAL-v2's multimodal slope is an order of magnitude smaller, diagnosing representation-level fusion as dependency-attenuating rather than immune"""
src = src[:i0] + new_cap + src[i1:]

P.write_bytes(src.encode('utf-8'))
print('part3 ok, size', len(src))
bad = [(i, hex(ord(c))) for i, c in enumerate(src) if ord(c) < 9 or (13 < ord(c) < 32)]
print('control chars:', len(bad))
