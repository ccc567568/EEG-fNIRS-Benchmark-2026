"""Final-form rewrite, part 4: screening retraction + decision guide + conclusion + minor fixes."""
from pathlib import Path

P = Path('/mnt/d/EEG-fNIRS/manuscript/main.tex')
src = P.read_bytes().decode('utf-8')

def rep(old, new):
    global src
    assert old in src, 'ANCHOR MISSING: ' + old[:90]
    src = src.replace(old, new, 1)

# ---- 1. Screening claim (iv): retract predictive language
old_iv_start = '(iv)~\\emph{The strongest precondition of fusion benefit is measurable before training}:'
old_iv_end = 'we therefore report it as a screening heuristic rather than a causal criterion.'
i0 = src.index(old_iv_start)
i1 = src.index(old_iv_end) + len(old_iv_end)
new_iv = r"""(iv)~\emph{A within-benchmark screening association exists but does not generalise}: across the 264 strata with paired gain and reference-base measurements, fusion gain correlates with the fNIRS-minus-EEG reference asymmetry at Spearman $\rho = 0.39$ ($p = 7.9{\times}10^{-11}$). Three analyses bound what this number means. First, the two quantities share the EEG reference as a common term (gain $= F - E$, asymmetry $= N - E$), which induces correlation even if all three scores were independent: a permutation null that resamples the shared term yields a null mean of $\rho \approx 0.55$, and the observed $0.39$ sits \emph{below} that null (permutation $p = 1.0$)---the association is consistent with mathematical coupling alone. Second, a partial Spearman controlling the shared term gives $\rho = 0.45$ ($p = 9.1{\times}10^{-15}$), so a residual association does exist beyond the coupling floor. Third, and decisively, a leave-one-task-out nested evaluation of the threshold rule reaches only 63\% sign accuracy within the benchmark, and cross-dataset transfer is poor: fitting the rule on the Shin/HEFMI tasks and testing on ds007554 gives 9.5\% accuracy, while the reverse direction gives 44\%---worse than the always-negative base rate in one direction. We therefore retract any version of the claim that fusion benefit is measurable in advance: the screening association is a descriptive property of this benchmark's task matrix, hypothesis-generating at best, and the decision-rule candidate below is offered for preregistered testing, not as a validated instrument"""
src = src[:i0] + new_iv + src[i1:]

# ---- 2. "Toward a positive decision rule" paragraph: align with coupling analysis
old_dr_start = '\\paragraph{Toward a positive decision rule.}'
old_dr_end = 'which inverts the literature\'s default of adding fNIRS wherever an EEG pipeline exists.'
i0 = src.index(old_dr_start)
i1 = src.index(old_dr_end) + len(old_dr_end)
new_dr = r"""\paragraph{A hypothesis, not a rule.} The descriptive association above does not survive the controls that a deployable decision rule requires: induced-coupling permutation tests place the raw correlation inside the null, and cross-dataset validation fails. What remains is a directional observation worth preregistering---positive-gain strata concentrate where the fNIRS reference is independently competitive (median asymmetry near zero), negative-gain strata where it trails EEG by double digits---together with its inversion of the literature's default: fNIRS is added wherever an EEG pipeline exists, without evidence that the added modality carries task-relevant signal. Whether ``fusion is worth its cost only where the added modality is independently competitive'' holds out of sample is an open question; this benchmark cannot answer it, and we do not claim otherwise"""
src = src[:i0] + new_dr + src[i1:]

# ---- 3. fig28 caption update
rep('Spearman $\\rho{=}0.66$, $p\\approx10^{-8}$. Positive gains concentrate where the added modality is independently competitive; descriptive screen, not a predictive claim.',
    'Spearman $\\rho{=}0.39$ raw, but a shared-term permutation null means $\\rho\\approx0.55$: the raw association is consistent with mathematical coupling. Partial correlation $\\rho{=}0.45$ survives the control, yet cross-dataset validation fails (9.5\\% in one direction); descriptive screen only, not a predictive instrument.')

# ---- 4. Decision guide fixes: 10^5-10^6 parameter claim + MI contradiction
old_dg_start = 'Second, at this benchmark\'s data scale---$4$--$17$k labelled windows per task---the $10^{5}$--$10^{6}$ parameter band offers the most reliable cost--performance trade-off, and no advantage accrues beyond a few million parameters;'
old_dg_end = 'the ratio is unpredictable per model.'
i0 = src.index(old_dg_start)
i1 = src.index(old_dg_end) + len(old_dg_end)
new_dg = r"""Second, model scale is not the decision variable: within this benchmark the mid-scale band ($10^{5}$--$10^{6}$ parameters) happens to dominate the frontier, but architecture family, modality count, and tuning budget are confounded with size---the largest models are exactly the published fusion architectures---so the observation is a description of this benchmark's matrix, not a capacity-scaling law. Third, no window-mixed number should enter any decision: a P1 score of $0.9$+ corresponds, for the median fusion family, to a session-held-out score roughly three-fifths to nine-tenths of that value, and the ratio is unpredictable per model"""
src = src[:i0] + new_dg + src[i1:]

# ---- 5. Fix motor imagery contradiction in decision guide
rep('on motor-execution and motor-imagery tasks with strong hemodynamic correlates (MA, and partially WG), most tested architectures gain over their own EEG arm and the added hardware cost is defensible; on working-memory and sustained-attention tasks (NBACK, DSR)',
    'on mental arithmetic and the HEFMI motor tasks (MA, HEFMI\\_P), where the fNIRS reference is independently competitive, most tested architectures gain over their own EEG arm and the added hardware cost is defensible; on motor imagery proper (MI) the evidence is mixed and architecture-specific (median own-EEG difference only $+1.1$pp); on working-memory and sustained-attention tasks (NBACK, DSR)')

# ---- 6. Conclusion rewrite
old_conc_start = 'On the final merged ledger the three research questions resolve as follows.'
# end at end of RQ2 sentence (before RQ3)
i0 = src.index(old_conc_start)
# find RQ3 marker in conclusion
rq3m = src.index('\\textbf{RQ3', i0)
new_conc12 = r"""On the frozen evidence base (181{,}236 admitted records, one deterministic ledger) the three research questions resolve as follows. \textbf{RQ1 (when does fusion help):} measured fusion value is task- and architecture-dependent, not uniform. Against a model's own EEG arm under exact pairing (149 strata, clock-solvable views excluded), the participant-paired difference medians $+0.7$pp overall but splits decisively by task: positive on MA (median $+4.7$pp) and HEFMI\_P ($+12.9$pp), null on MI and WG, and negative on DSR ($-2.6$pp; 12 of 17 strata negative) and NBACK ($-4.7$pp; 13 of 16 negative, none positive). A capacity caveat is structural: the fusion arm carries median $2.25\times$ the parameters of its own-EEG arm, so negative comparisons cannot reflect a smaller fusion model; capacity-scaled EEG-only controls bound the reverse concern. Against the two independent references the requirement is stricter still: across all nineteen candidates in 189 dual-complete strata, \textbf{no stratum is significantly positive against both references on the same folds} under bootstrap, Bonferroni, or FDR criteria, and a power census shows the null is informative at the literature's claimed scale (median minimum detectable effect 9.9pp; 95 strata powered for 10pp, none for 3pp). \textbf{RQ2 (how does the evaluation setting change the answer):} the dominant confound is the held-out unit itself---on the 178-cell intersection (clock-solvable views excluded), the median P1$-$P2 gap is $+13.4$pp for fusion arms against $+3.5$pp for matched EEG arms (difference-in-gaps median $+5.4$pp, cluster CI for the mean $[+3.5, +13.9]$; participant-level $+8.8$pp), so window mixing inflates the fusion evaluation far beyond the data's own EEG baseline"""
src = src[:i0] + new_conc12 + src[rq3m:]

P.write_bytes(src.encode('utf-8'))
print('part4 ok, size', len(src))
bad = [(i, hex(ord(c))) for i, c in enumerate(src) if ord(c) < 9 or (13 < ord(c) < 32)]
print('control chars:', len(bad))
