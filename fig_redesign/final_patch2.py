"""Final-form rewrite, part 2: RQ1 dual-reference + own-EEG narrative replaced
with frozen-ledger numbers. Byte-precise anchored replacements."""
from pathlib import Path

P = Path('/mnt/d/EEG-fNIRS/manuscript/main.tex')
src = P.read_bytes().decode('utf-8')

def rep(old, new, count=1):
    global src
    assert old in src, 'ANCHOR MISSING: ' + old[:100]
    src = src.replace(old, new, count)

# ---- 1. Replace the 40-strata narrative + expansion whiplash with frozen-direct account
old_block_start = 'The example makes the reference choice consequential: improvement over EEG alone is insufficient'
old_block_end = 'so ``not significant\'\' and ``no effect\'\' are separately quantified throughout the supplement.'
i0 = src.index(old_block_start)
i1 = src.index(old_block_end) + len(old_block_end)
new_block = r"""The example makes the reference choice consequential: improvement over EEG alone is insufficient to describe a gain over both single-modality alternatives. We therefore evaluate every fusion candidate against both independent references on identical test instances, pairing candidate and reference per case on the frozen ledger wherever the split hash certifies identical train/validation/test instances. This pairing covers all nineteen fusion candidates---the fifteen published architectures and the four structural baselines---for 670 candidate$\times$reference contrast rows over 189 candidate$\times$task$\times$protocol strata in which both references are jointly paired (\texttt{analysis/frozen\_dual\_reference.csv}). Three statements summarise the matrix. First, \textbf{no stratum supports fusion beating both references on the same folds}---under the participant-pooled bootstrap-sign rule, under Pratt signed-rank tests with family-wise Bonferroni control (family $m = 578$ testable rows, $\alpha = 8.7{\times}10^{-5}$), or under FDR control; the count is unchanged when the four clock-solvable ds007554 views are excluded. Second, the reference asymmetry is structural, not noise: against the EEGNet reference 48 rows are significantly positive but 69 significantly negative after correction, while against the fNIRS-CNN reference only 12 rows are significantly positive and 48 significantly negative---the strata that beat the fNIRS reference largely lose to EEGNet and vice versa. Third, the null is informative only at the literature's own scale: a power census over the 189 dual-complete strata (80\% power at the corrected threshold) gives a median minimum detectable effect of 9.9pp; no stratum resolves a ${\pm}$3pp dual win, 27 resolve 5pp, and 95 resolve 10pp. Because double-digit fusion gains are what the literature claims, the absence of any dual win is evidence against literature-scale complementarity; it is not evidence against small sub-5pp gains, which this design cannot resolve, and we do not claim otherwise. Two further qualifications are quantified rather than hidden: 105 rows are structurally untestable at the corrected threshold (too few participants for any attainable signed-rank $p$), and 368 of the 670 rows are single-seed strata---both limitations are flagged per row in the released table. The one stratum that appeared positive against both references under a narrower pairing in intermediate versions of this audit (AttnFusion$\times$HEFMI\_N, P3) does not survive the completed pairing: its fNIRS-side interval crosses zero ($-0.3$pp, CI $[-2.5, +1.8]$), and we report the expanded analysis directly as the primary result."""
src = src[:i0] + new_block + src[i1:]

# ---- 2. Replace the post-forest narrative paragraph (line 238) with frozen-consistent version
old2_start = 'The four baseline recipes keep the MA/HEFMI pattern:'
old2_end = 'which requires no reference-model choice at all.'
i0 = src.index(old2_start)
i1 = src.index(old2_end) + len(old2_end)
new2 = r"""The sign structure of these contrasts is organised by task rather than by architecture family. On MA and the HEFMI tasks, fusion arms of several candidates exceed the EEG reference by double-digit margins (up to $+14.4$pp participant-paired) while remaining within ${\pm}$2pp of the fNIRS reference; on DSR the direction inverts---candidates trail EEGNet by up to $-38.9$pp yet exceed the fNIRS reference by up to $+38.8$pp where that reference itself collapses under subject holdout. ``Fusion beats EEG'' and ``fusion beats fNIRS'' are therefore both supported somewhere and nowhere jointly: the reference modality whose score survives the held-out unit is exactly the one the fusion arm fails to exceed. This inversion, not any single stratum, is the matrix's central object."""
src = src[:i0] + new2 + src[i1:]

# ---- 3. Wilcoxon m=78 paragraph -> aligned with frozen counts
old3_start = 'Participant-level paired tests sharpen the same asymmetry.'
old3_end = 'including the sparse $n{=}3$ cells that were excluded from testing.'
i0 = src.index(old3_start)
i1 = src.index(old3_end) + len(old3_end)
new3 = r"""Participant-level paired tests sharpen the same asymmetry. Under Pratt signed-rank tests with Bonferroni control across the testable dual-reference family, every surviving positive contrast is against the EEG reference and concentrated on MA under P3 (the four baseline recipes, $+11.8$ to $+14.4$pp); no positive contrast against the fNIRS reference survives correction anywhere in the matrix. Cells with fewer than 10 participants ($n{=}3$ in the sparsest cases) are displayed in Figure~\ref{fig:violin} without interval estimates and excluded from testing---a signed-rank interval or bootstrap interval at that sample size would imply a precision the data do not carry."""
src = src[:i0] + new3 + src[i1:]

# ---- 4. Own-EEG final-pairing paragraphs (85-cell + 59-stratum) -> frozen 149-strata per-task account
old4_start = '\\paragraph{Own-architecture EEG arm, final pairing.}'
old4_end = 'both orderings agree that the sign of the fusion--EEG-arm difference is task- and architecture-dependent.'
i0 = src.index(old4_start)
i1 = src.index(old4_end) + len(old4_end)
new4 = r"""\paragraph{Own-architecture EEG arm.} The strongest version of the RQ1 question compares each fusion candidate not to a separate reference model but to its own architecture with the fNIRS pathway disabled (\texttt{eeg\_only} variant, same training harness). Budget-matching is structural rather than assumed: a census of all 22{,}307 generated configurations finds the two arms differing in exactly one field---the \texttt{eeg\_only} flag---with identical epochs, learning rate, weight decay, batch size, patience, and validation ratio within every model family (\texttt{docs/r5\_budget\_seed\_report.md}). One capacity asymmetry is intrinsic to the design and we report it rather than control it away: because the fNIRS encoder and fusion head are removed, the own-EEG arm carries fewer parameters than its fusion parent---across the 21 models with both arms populated the ratio is median $2.25\times$ (Table~\ref{tab:params}), so a negative fusion--EEG comparison cannot be attributed to a smaller fusion model, but a positive one could in principle reflect capacity rather than modality. Two observations bound this concern: the capacity-scaled EEG-only controls (\texttt{eegnet\_v2w}/${\sim}$150k, \texttt{eegnet\_v2x}/${\sim}$0.5M) do not outperform the canonical 3.7k-parameter EEGNet arm on the tasks where fusion gains are positive, and the sign of the fusion--EEG-arm difference is organised by task rather than by the size of the parameter gap.

On the frozen ledger, exact pairing (identical code signature, split hash, seed, and test-set composition) yields \textbf{149 candidate$\times$task strata} with both arms populated, excluding the clock-solvable ds007554 views (\texttt{analysis/frozen\_own\_\allowbreak eeg\_\allowbreak p2.csv}). The participant-paired fusion$-$own-EEG difference medians $+0.7$pp across strata and is decisively task-organised rather than uniform (Table~\ref{tab:owneeg}): positive on MA (median $+4.7$pp; 9 of 16 strata with positive bootstrap intervals against 2 negative) and strongest on HEFMI\_P (median $+12.9$pp; 9 of 13 positive, none negative), absent on MI and WG (medians $+1.1$pp and $+0.3$pp; most strata null), and \emph{negative} on DSR (median $-2.6$pp; 12 of 17 negative against 1 positive) and NBACK (median $-4.7$pp; 13 of 16 negative, none positive). On DSR the penalty replicates participant-consistently in a same-fold dual-arm audit over 78 frozen splits: the fusion arm trails its own EEG arm by $-10.9$pp for EarlyConcat (all 26 participants negative) and $-13.0$pp for CrossAttn-v2. Fusion therefore does not uniformly help or uniformly hurt even under the strongest control this design offers: it helps exactly the task families where the fNIRS reference is independently informative, and it costs exactly where the second pathway injects estimation noise into a problem the EEG stream already solves."""
src = src[:i0] + new4 + src[i1:]

# ---- 5. forest figure caption: kill stale 1-of-40 reference
rep('the single stratum positive on both panels (AttnFusion$\\times$HEFMI\\_N, P3) is the 1-of-40 dual win.',
    'no stratum is positive on both panels under the frozen expanded pairing.')

P.write_bytes(src.encode('utf-8'))
print('part2 ok, size', len(src))
bad = [(i, hex(ord(c))) for i, c in enumerate(src) if ord(c) < 9 or (13 < ord(c) < 32)]
print('control chars:', len(bad))
