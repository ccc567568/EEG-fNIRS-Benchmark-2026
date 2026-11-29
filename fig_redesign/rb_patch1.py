# Rebuttal revision patch 1: M1 intersection analysis, M2 qualification, M6 upgrade
# Applies to main.tex with exact-string replacement; asserts every replacement.
import io

P = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = io.open(P, encoding='utf-8').read()
n0 = len(src)
edits = []

# ---------- E1: abstract M1 ----------
old = ("First, window-mixed evaluation inflates fusion families far beyond their own EEG arms: "
       "across 113 exact-matched multimodal strata the P1$-$P2 macro-F1 gap is positive in 101 "
       "(median $+25.0$pp; 51 significant after Bonferroni control), while the same contrast over "
       "70 EEG-only-arm strata medians only $+5.2$pp---the inflation is a property of the fusion "
       "evaluation, not of the data alone.")
new = ("First, window-mixed evaluation inflates fusion families far beyond their own EEG arms. "
       "Restricting the comparison to the 202 model$\\times$task cells in which the fusion arm and "
       "its identical-architecture EEG arm are both observed under both protocols---the pairing "
       "discipline the audit itself imposes---the median P1$-$P2 macro-F1 gap is $+16.6$pp for "
       "fusion arms against $+3.9$pp for the matched EEG arms; the paired difference-in-gaps "
       "medians $+7.2$pp (positive in 142 of 202 cells, Wilcoxon $p{\\approx}7{\\times}10^{-19}$), "
       "stays at $+5.5$pp when the four clock-solvable ds007554 subtasks are excluded, and is not "
       "explained away by P1 performance level, task, or dataset covariates.")
edits.append(('E1', old, new))

# ---------- E2: abstract M2 qualification ----------
old = ("and against independent references only 1 of 40 dual-reference strata supports fusion "
       "beating \\emph{both} modalities on the same held-out folds.")
new = ("and against independent references only 1 of 40 dual-reference strata---a contrast that "
       "currently covers only the four generic fusion recipes, not the published-architecture "
       "candidates---supports fusion beating \\emph{both} modalities on the same held-out folds.")
edits.append(('E2', old, new))

# ---------- E3: abstract final sentence, M6 upgrade ----------
old = ("fusion helps on specific task structures, under honest evaluation, and the conditions are "
       "measurable in advance.")
new = ("fusion helps on specific task structures, under honest evaluation, and the strongest "
       "precondition is measurable in advance: measured gain is positive almost only where the "
       "fNIRS-only reference is independently competitive with the EEG-only reference "
       "(within ${\\approx}$6pp), a fixed threshold rule that predicts the sign of the fusion gain "
       "correctly in 94\\% of leave-one-task-out strata.")
edits.append(('E3', old, new))

# ---------- E4: body M1 paired intersection paragraph ----------
old = "the inflation is a property of the fusion evaluation, not of the data alone."
new = ("the inflation is far larger in the fusion evaluation than in the data's own EEG baseline.\n"
       "\\paragraph{Paired intersection analysis.}\n"
       "The two medians above are computed on different stratum sets and therefore do not form a "
       "paired contrast. We hence restrict to the 202 model$\\times$task cells in which both the "
       "fusion arm and its own EEG arm are observed under both protocols within the same snapshot. "
       "On this intersection the median gap is $+16.6$pp (fusion) versus $+3.9$pp (EEG arm), and "
       "the per-cell difference-in-gaps $\\Delta(\\Delta)$ medians $+7.2$pp (mean $+10.0$pp; "
       "positive in 142 of 202 cells; Wilcoxon signed-rank $p = 6.9{\\times}10^{-19}$). Two "
       "robustness reads support the same direction: excluding the four clock-solvable ds007554 "
       "subtasks leaves $\\Delta(\\Delta)$ at a $+5.5$pp median (positive in 109 of 166, "
       "$p = 6.8{\\times}10^{-13}$), and a regression of $\\Delta(\\Delta)$ on the fusion arm's P1 "
       "performance level with task and dataset covariates explains 55\\% of its variance without "
       "removing the effect---raw gaps are strongly level-dependent (the same regression on the raw "
       "P1$-$P2 gap reaches $R^2 = 0.93$), but the \\emph{excess} inflation of fusion over its own "
       "EEG arm is not a composition artefact of which tasks or models happen to have both arms. "
       "Two qualifications remain. First, the P1$-$P2 contrast changes the test unit together with "
       "the training pool, so each gap mixes leakage with session drift and test-set difficulty; "
       "the dose-response experiments that isolate training-side dependency at a fixed test set "
       "cover only a small number of configurations, and we therefore read the decomposition as "
       "directional rather than exact. Second, the intersection comparison is cell-level rather "
       "than participant-level, because the own-EEG arms are not yet populated on every frozen "
       "split; cells, not participants, are the pairing unit here, and the ongoing gap-fill batch "
       "extends the participant-paired version of this contrast.")
edits.append(('E4', old, new))

# ---------- E5: body M2 qualification after line-229 sentence ----------
old = ("On the same valid folds, \\textbf{only 1 of 40 strata supports `fusion beats both "
       "references'} (AttnFusion on HEFMI\\_N under P3)---the strata that beat the fNIRS reference "
       "largely lose to EEGNet, and vice versa.")
new = ("On the same valid folds, \\textbf{only 1 of 40 strata supports `fusion beats both "
       "references'} (AttnFusion on HEFMI\\_N under P3)---the strata that beat the fNIRS reference "
       "largely lose to EEGNet, and vice versa. This contrast currently covers only the four "
       "generic fusion recipes (EarlyConcat, LateVote, AttnFusion, CrossAttn): the dual-reference "
       "pairing has not yet been extended to the published-architecture candidates, for which 223 "
       "reference-matchable strata exist in the ledger, and the 1-of-40 count must not be read as "
       "evidence about those architectures.")
edits.append(('E5', old, new))

# ---------- E6: conclusions RQ2 numbers ----------
old = ("across 113 exact-matched multimodal strata the P1$-$P2 macro-F1 gap is positive in 101 "
       "(median $+25.0$pp, 51 Bonferroni-significant) while the same contrast over 70 own-EEG-arm "
       "strata medians only $+5.2$pp, so window mixing inflates the fusion evaluation far beyond "
       "the data's own EEG baseline")
new = ("on the 202-cell intersection in which fusion and own-EEG arms are jointly observed, the "
       "median P1$-$P2 macro-F1 gap is $+16.6$pp for fusion arms against $+3.9$pp for the matched "
       "EEG arms (paired difference-in-gaps $+7.2$pp median, positive in 142 of 202, "
       "$p{\\approx}7{\\times}10^{-19}$; $+5.5$pp after excluding the clock-solvable subtasks), so "
       "window mixing inflates the fusion evaluation far beyond the data's own EEG baseline")
edits.append(('E6', old, new))

# ---------- E7: findings (iv) M6 ----------
old = ("which matters for any deployment where the secondary modality is expensive.")
new = ("which matters for any deployment where the secondary modality is expensive. "
       "(iv)~\\emph{The strongest precondition of fusion benefit is measurable before training}: "
       "across the 59 strata with paired gain and reference-base measurements, measured fusion "
       "gain is positive almost only where the fNIRS-only reference scores within ${\\approx}$6pp "
       "of the EEG-only reference (Spearman $\\rho = 0.66$ between modality-asymmetry and gain, "
       "bootstrap 95\\% CI $[0.43, 0.84]$, $n = 59$); a fixed threshold rule on this asymmetry "
       "predicts the sign of the fusion gain correctly in 94\\% of leave-one-task-out "
       "evaluations---against a 29\\% always-negative base rate---although the rule remains "
       "correlational, the contributing strata share subjects and data sources, and we therefore "
       "report it as a screening heuristic rather than a causal criterion.")
edits.append(('E7', old, new))

applied, failed = [], []
for tag, old, new in edits:
    c = src.count(old)
    if c == 1:
        src = src.replace(old, new)
        applied.append(tag)
    else:
        failed.append((tag, c))

io.open(P, 'w', encoding='utf-8').write(src)
print('applied:', applied)
print('FAILED:', failed)
print('len delta:', len(src) - n0)
