# Rebuttal patch 5: correct R2 text against verified CSV (docs/e2_owneeg_doseresponse.csv)
# Key corrections: coverage is THREE configs (early_concat complete), exact ratios 5.9-29.2x,
# add paired slope-difference significance, all values cross-checked vs e2_paired_stats.txt.
import io

P = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = io.open(P, encoding='utf-8').read()
edits = []

# ---- C1: rewrite the R2 body paragraph with verified numbers ----
old = ("The missing causal control---the same injection applied to the identical-architecture "
       "EEG arm on \\emph{the same test instances}---now exists for two configurations on two "
       "tasks. Across 1{,}566 multimodal/own-EEG case pairs with per-case split-hash equality "
       "(29 participants $\\times$ 3 seeds per cell), the fusion arm's score responds to the "
       "injected dependency 6--28 times faster than its own EEG arm's. On MA, raising nominal "
       "$\\rho$ from 0 to 0.7 lifts AttnFusion's multimodal score from 0.733 to 0.954 "
       "($+22.2$pp) against $+2.0$pp for its EEG arm (0.706$\\to$0.726; sensitivity ratio "
       "11$\\times$); CrossAttn-v2 moves $+20.4$pp against $+3.4$pp (6$\\times$). On MI the "
       "asymmetry widens: AttnFusion $+24.8$pp against $+1.5$pp (16$\\times$), CrossAttn-v2 "
       "$+25.2$pp against $+0.9$pp (28$\\times$). Two implications follow. First, the excess "
       "inflation of fusion evaluations is not a passive property of the data---the EEG arm of "
       "the same architecture, exposed to the same corrupted training pool, barely responds; "
       "the cross-modal pathway is the conduit through which window-mixing reaches the fusion "
       "score. Second, the clean baseline is honest about the benefit: at $\\rho{=}0$ the "
       "fusion advantage on MA is 2.7pp (0.733 vs 0.706), far below what the injected "
       "condition produces---the large fusion gains that window-mixed evaluations report are, "
       "in substantial part, artefacts of the dependency they inject. Coverage remains two "
       "recipes on two tasks plus partial earlier cohorts, so we report the ratio as a "
       "mechanism demonstration rather than a universal constant; the realized-contamination "
       "rescaling above applies to both arms symmetrically.")
new = ("The missing causal control---the same injection applied to the identical-architecture "
       "EEG arm on \\emph{the same test instances}---now exists for three configurations on two "
       "tasks. Across 1{,}566 multimodal/own-EEG case pairs with per-case split-hash equality "
       "(29 participants $\\times$ 3 seeds per cell, every hash verified), the fusion arm's "
       "score responds to the injected dependency sixfold-to-thirtyfold faster than its own "
       "EEG arm's. Raising nominal $\\rho$ from 0 to 0.7 lifts the multimodal slope by "
       "$+20.4$ to $+27.3$pp across the six cells against only $+0.9$ to $+3.4$pp for the "
       "matched EEG arms (per-cell sensitivity ratios 5.9--29.2$\\times$); the paired "
       "slope-difference is itself significant in every cell (Wilcoxon signed-rank "
       "$p = 1.3{\\times}10^{-15}$ to $3.3{\\times}10^{-12}$, $n = 87$; "
       "\\texttt{docs/e2\\_owneeg\\_doseresponse.csv}). On MA, AttnFusion inflates "
       "0.733$\\to$0.954 ($+22.2$pp) against $+2.0$pp for its EEG arm; on MI, CrossAttn-v2 "
       "inflates $+25.2$pp against $+0.9$pp. Two implications follow. First, the excess "
       "inflation of fusion evaluations is not a passive property of the data---the EEG arm "
       "of the same architecture, exposed to the same corrupted training pool, barely "
       "responds; the cross-modal pathway is the conduit through which window-mixing reaches "
       "the fusion score. Second, the clean baseline is honest about the benefit: at "
       "$\\rho{=}0$ the fusion advantage on MA is $+2.7$pp (0.733 vs 0.706; n.s. for "
       "AttnFusion, $p = 0.11$), far below what the injected condition produces---the large "
       "fusion gains that window-mixed evaluations report are, in substantial part, artefacts "
       "of the dependency they inject. Coverage remains three recipes on two tasks plus "
       "partial earlier cohorts, so we report the ratio as a mechanism demonstration rather "
       "than a universal constant; the realized-contamination rescaling above applies to both "
       "arms symmetrically.")
edits.append(('C1', old, new))

# ---- C2: abstract range correction ----
old = ("under fixed-test dependency injection the fusion "
       "arm's score inflates 6--28 times faster than its own EEG arm's on identical test "
       "instances.")
new = ("under fixed-test dependency injection the fusion "
       "arm's score inflates sixfold-to-thirtyfold faster than its own EEG arm's on identical "
       "test instances ($p < 10^{-11}$ in every cell).")
edits.append(('C2', old, new))

# ---- C3: conclusions RQ2 range correction ----
old = ("fusion arms inflate 6--28 "
       "times faster than the identical architecture's EEG arm on identical test instances;")
new = ("fusion arms inflate sixfold-to-thirtyfold faster than the identical architecture's "
       "EEG arm on identical test instances (three recipes $\\times$ two tasks, paired "
       "$p < 10^{-11}$ per cell);")
edits.append(('C3', old, new))

applied, failed = [], []
for tag, old, new in edits:
    c = src.count(old)
    if c == 1:
        src = src.replace(old, new)
        applied.append(tag)
    else:
        failed.append((tag, c))
io.open(P, 'w', encoding='utf-8').write(src)
print('applied:', applied, '| failed:', failed)
print('ctrl:', sum(1 for ch in src if ord(ch) < 32 and ch != '\n'))

# ---- ICME: fix ratio range there too ----
Q = '/mnt/d/EEG-fNIRS/manuscript/main_icme.tex'
s = io.open(Q, encoding='utf-8').read()
o2 = "the fusion arm responds 6--28$\\times$ faster than its EEG arm"
n2 = "the fusion arm responds sixfold-to-thirtyfold faster than its EEG arm"
if s.count(o2) == 1:
    s = s.replace(o2, n2)
    io.open(Q, 'w', encoding='utf-8').write(s)
    print('icme ratio corrected')
else:
    print('icme ratio anchor count:', s.count(o2))
