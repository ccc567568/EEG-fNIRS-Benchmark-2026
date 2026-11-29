"""IF critical-correctness sync patch: mirror main.tex final-form key claims."""
from pathlib import Path

P = Path('/mnt/d/EEG-fNIRS/manuscript/main_if.tex')
src = P.read_text(encoding='utf-8')

def rep(old, new):
    global src
    assert old in src, 'ANCHOR MISSING: ' + old[:90]
    src = src.replace(old, new, 1)

# 1. Abstract screening claim -> retraction
rep('''and the strongest precondition is measurable in advance: measured gain is positive almost only where the fNIRS-only reference is independently competitive with the EEG-only reference (within ${\\approx}$6pp), a fixed threshold rule that predicts the sign of the fus''',
    '''though a within-benchmark screening association between fusion gain and modality difficulty asymmetry does not survive coupling controls or cross-dataset validation, and we report it as hypothesis-generating only.XX''')
# fix the severed sentence: find what followed and repair
import re
m = re.search(re.escape('only.XX') + r'[^.]*\.', src)
if m:
    src = src.replace(m.group(0), 'only.', 1)

# 2. Discussion point (iv) -> coupling-aware retraction (mirror main.tex)
i0 = src.index('(iv)~\\emph{The strongest precondition of fusion benefit is measurable before training}:')
i1 = src.index('screening heuristic rather than a causal criterion.', i0) + len('screening heuristic rather than a causal criterion.')
new_iv = ('(iv)~\\emph{A within-benchmark screening association exists but does not generalise}: across the 264 strata with paired gain and reference-base measurements, fusion gain correlates with the fNIRS-minus-EEG reference asymmetry at Spearman $\\rho = 0.39$ ($p = 7.9{\\times}10^{-11}$), but the two quantities share the EEG reference as a common term---a permutation null over the shared term means $\\rho \\approx 0.55$, placing the raw association inside the coupling null (permutation $p = 1.0$). A partial correlation survives ($\\rho{=}0.45$), yet cross-dataset validation of the threshold rule fails (9.5\\% sign accuracy in one direction, 44\\% in the other). The association is therefore descriptive and hypothesis-generating, not a screening instrument')
src = src[:i0] + new_iv + src[i1:]

# 3. 1-of-40 narrative -> frozen expanded result as primary
rep('''On the same valid folds, \\textbf{only 1 of 40 strata supports `fusion beats both references'} (AttnFusion on HEFMI\\_N under P3)---the strata that beat the fNIRS reference largely lose to EEGNet, and vice versa.''',
    '''Under the completed hash-verified pairing---all nineteen fusion candidates, 189 dual-complete strata---\\textbf{no stratum supports fusion beating both references on the same folds} under bootstrap, Bonferroni (family $m = 578$ testable rows), or FDR criteria; the strata that beat the fNIRS reference largely lose to EEGNet, and vice versa. A power census gives a median minimum detectable effect of 9.9pp across the dual-complete strata (95 strata powered for a 10pp dual win, none for 3pp), so the null is informative at the literature's claimed effect scale but not against small sub-5pp gains.''')

# 4. forest caption stale bit
rep('the single stratum positive on both panels (AttnFusion$\\times$HEFMI\\_N, P3) is the 1-of-40 dual win.',
    'no stratum is positive on both panels under the frozen expanded pairing.')

# 5. rho 0.66 cleanup in any remaining decision-rule paragraph
src = src.replace('Spearman $\\rho{=}0.66$ ($p{=}1.1\\times10^{-8}$, $n{=}59$)', 'Spearman $\\rho{=}0.39$ raw ($p{=}7.9\\times10^{-11}$, $n{=}264$), within a shared-term coupling null of mean $\\rho \\approx 0.55$')
src = src.replace('Spearman $\\rho = 0.66$', 'Spearman $\\rho = 0.39$')

# 6. 222,435 -> frozen counts in ledger declarations
src = src.replace('222{,}435 unique records', '181{,}236 admitted records consolidated from 242{,}229 raw ledger lines')
src = src.replace('222{,}435', '242{,}229')

P.write_text(src, encoding='utf-8')
print('if ok, size', len(src))
bad = [(i, hex(ord(c))) for i, c in enumerate(src) if ord(c) < 9 or (13 < ord(c) < 32)]
print('control chars:', len(bad))
