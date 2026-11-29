# Rebuttal patch 2: integrate M2 expansion + M3 unified statistics into main.tex
import io

P = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = io.open(P, encoding='utf-8').read()
edits = []

# ---- F1: abstract — replace the qualified 1-of-40 with expansion result ----
old = ("and against independent references only 1 of 40 dual-reference strata---a contrast that "
       "currently covers only the four generic fusion recipes, not the published-architecture "
       "candidates---supports fusion beating \\emph{both} modalities on the same held-out folds.")
new = ("and against independent references, extending the dual-reference pairing to all nineteen "
       "fusion candidates including the fifteen published architectures (379 strata, paired across "
       "code versions wherever per-case split hashes certify identical test instances), "
       "\\emph{no} stratum supports fusion beating \\emph{both} modalities on the same held-out "
       "folds under any of bootstrap, Bonferroni, or FDR criteria.")
edits.append(('F1', old, new))

# ---- F2: body — replace the E5 qualification with the full expansion result ----
old = ("This contrast currently covers only the four "
       "generic fusion recipes (EarlyConcat, LateVote, AttnFusion, CrossAttn): the dual-reference "
       "pairing has not yet been extended to the published-architecture candidates, for which 223 "
       "reference-matchable strata exist in the ledger, and the 1-of-40 count must not be read as "
       "evidence about those architectures.")
new = ("\\paragraph{Expanded dual-reference pairing.}\n"
       "The contrast above covers the original within-block pairing. We therefore re-paired the "
       "frozen ledger across code versions, admitting every case in which the per-case split hash "
       "certifies identical train/validation/test instances between the candidate and the "
       "reference arm. The expansion covers all nineteen fusion candidates---including the fifteen "
       "published architectures at 9--23 strata each---for 379 candidate$\\times$task$\\times$"
       "protocol strata and 525 candidate$\\times$reference contrast rows "
       "(\\texttt{analysis/dual\\_reference\\_expanded.csv}). Under the participant-pooled "
       "bootstrap-sign rule, \\textbf{no stratum is significantly positive against both references "
       "on the same folds}; the single original dual win (AttnFusion$\\times$HEFMI\\_N, P3, whose "
       "fNIRS-side interval lower bound was $+0.003$pp) does not survive the fuller pairing---its "
       "fNIRS-side interval crosses zero ($-0.3$pp, CI $[-2.5, +1.8]$). The reference asymmetry "
       "replicates at scale: under Pratt signed-rank tests with family-wise Bonferroni control "
       "(family $m = 443$, $\\alpha = 1.1{\\times}10^{-4}$), 30 rows are significantly positive "
       "against the EEG reference but 69 are significantly negative, while only 12 rows are "
       "significantly positive against the fNIRS reference. Two statistical qualifications are "
       "intrinsic to the design and we report them rather than hide them: 85 of the 525 rows have "
       "so few participants that the minimum attainable signed-rank p-value exceeds the corrected "
       "threshold---no effect size could have made them significant---and 97 rows are instead "
       "\\emph{equivalent} to zero under a TOST test at the pre-specified $\\pm$2pp margin, so "
       "``not significant'' and ``no effect'' are separately quantified throughout the supplement.")
edits.append(('F2', old, new))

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
bad = sum(1 for ch in src if ord(ch) < 32 and ch not in '\n')
print('control chars:', bad)
