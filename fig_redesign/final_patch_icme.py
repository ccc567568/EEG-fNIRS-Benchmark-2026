"""ICME critical-correctness sync patch."""
from pathlib import Path

P = Path('/mnt/d/EEG-fNIRS/manuscript/main_icme.tex')
src = P.read_text(encoding='utf-8')

def rep(old, new):
    global src
    assert old in src, 'ANCHOR MISSING: ' + old[:90]
    src = src.replace(old, new, 1)

# 1. Abstract: frozen ledger + retract measurable-in-advance
rep('organising four public data sources, seventeen tasks, and 29 model configurations into a declarative matrix of 222{,}435 run records,',
    'organising four public data sources, seventeen tasks, and 29 model configurations into a frozen evidence base of 181{,}236 admitted run records consolidated from 242{,}229 raw ledger lines,')

rep('Fusion helps only under conditions measurable in advance.',
    'Within-benchmark screening associations do not survive coupling controls and cross-dataset validation: fusion benefit is not measurable in advance on current evidence.')

# 2. Contributions: frozen ledger + GPU hours
rep('222{,}435 deduplicated run records (${\\approx}$3.4k measured GPU-hours),',
    'a frozen ledger of 181{,}236 admitted run records adjudicated from 242{,}229 raw lines (${\\approx}$3.9k measured GPU-hours),')

# 3. Dual-reference 1-of-40 -> expanded pairing result
rep('''The winning sets barely intersect---\\textbf{only 1 of 40 strata supports fusion beating both modalities on the same held-out folds}.''',
    '''The winning sets barely intersect, and re-pairing the frozen ledger across code versions wherever split hashes certify identical test instances---all nineteen fusion candidates, 189 dual-complete strata---finds \\textbf{no stratum supporting fusion beating both modalities on the same held-out folds} under bootstrap, Bonferroni, or FDR criteria; a power census gives a median minimum detectable effect of 9.9pp, so the null is informative at the literature's claimed effect scale.''')

# 4. Table caption: qualify the 40-stratum view as the strict-pairing subset
rep('''\\caption{Sign counts of participant-bootstrap intervals over all 40 recorded dual-reference strata: significantly positive / negative / non-significant. On the same valid folds only \\textbf{1 of 40} strata is significantly positive against \\emph{both} references (AttnFusion on HEFMI\\_N, P3).}''',
    '''\\caption{Sign counts of participant-bootstrap intervals over the 40 strictly paired dual-reference strata (significantly positive / negative / non-significant). Under the expanded hash-verified pairing over all nineteen candidates (189 dual-complete strata), no stratum is significantly positive against \\emph{both} references after multiplicity control; the one positive cell visible here does not survive the fuller pairing.}''')

# 5. rho 0.66 screening claim -> coupling-aware retraction
rep('''and the strongest pre-measurable predictor of the gain sign is the modality difficulty asymmetry (fNIRS-only minus EEG-only baseline, $\\rho{=}0.66$)---fusion is worth its cost only where the added modality is independently competitive.''',
    '''and the modality difficulty asymmetry correlates with the gain sign at $\\rho{=}0.39$---an association that does not survive a shared-term permutation null (null mean $\\rho \\approx 0.55$) as a raw correlation, leaves a partial-correlation residue ($\\rho{=}0.45$), and fails cross-dataset validation (9.5\\% sign accuracy in one direction); we report it as hypothesis-generating only, not as a deployable screening rule.''')

P.write_text(src, encoding='utf-8')
print('icme ok, size', len(src))
bad = [(i, hex(ord(c))) for i, c in enumerate(src) if ord(c) < 9 or (13 < ord(c) < 32)]
print('control chars:', len(bad))
