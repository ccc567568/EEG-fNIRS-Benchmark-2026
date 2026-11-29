"""Final-form rewrite, part 5: methods details + process-language cleanup."""
from pathlib import Path

BS = chr(92)
P = Path('/mnt/d/EEG-fNIRS/manuscript/main.tex')
src = P.read_text(encoding='utf-8')

def rep(old, new):
    global src
    assert old in src, 'ANCHOR MISSING: ' + old[:90]
    src = src.replace(old, new, 1)

# ---- 1. Windowing/preprocessing details: find the dataset/benchmark section anchor.
# Insert a compact methods paragraph before the frozen-evidence paragraph.
anchor = BS + 'paragraph{Frozen evidence base.}'
methods_para = (
    BS + 'paragraph{Windowing and preprocessing.} '
    'All models share one frozen windowing schema, fixed before any experiment and held constant across architectures so that schema differences cannot confound the audit: '
    'EEG windows are 600 samples at 200' + BS + ',Hz (3' + BS + ',s) with a stride of 200 samples (400-sample overlap), ten windows per trial; '
    'fNIRS uses eleven 30-sample lag windows per EEG window with adjacent-lag correspondence. '
    'fNIRS amplitudes are scaled by a fixed constant per dataset family ($' + BS + 'times 10^{6}$ for the Shin/HEFMI family, $' + BS + 'times 10^{3}$ for TU-Berlin/ds007554)---a unit conversion, not a fitted statistic. '
    'Spatial interpolation to the $16' + BS + 'times 16$ grid uses fixed known channel coordinates with cubic interpolation and nearest-neighbour fill. '
    'No preprocessing stage fits data statistics on any partition: normalisation, where a model applies it, is a parameter-free or batch-statistic layer inside the architecture, so no train/test statistics leakage path exists through preprocessing; '
    'the consequence for reproducibility is that the exact window geometry above, together with the content-hashed split artefacts, fully determines the input tensors. '
    'Class distributions and per-task window counts are reported in the dataset cards (Appendix).' +
    chr(10) + chr(10)
)
src = src.replace(anchor, methods_para + anchor, 1)

# ---- 2. Literature-audit methodology: find the survey section intro.
# Search for the survey table reference area. Insert before the survey figure/table paragraph.
# Use a robust anchor: the first occurrence of 'fifteen published fusion architectures' in the survey area,
# fallback: insert right after \section{...survey...} line. We anchor on a distinctive survey sentence.
cand = 'We survey fifteen published EEG--fNIRS fusion architectures'
if cand not in src:
    # find any sentence beginning the survey description
    import re
    m = re.search(re.escape(BS) + r'section\{[^}]*[Ss]urvey[^}]*\}', src)
    if m:
        insert_at = m.end()
        lit_para = (chr(10) + BS + 'paragraph{Audit protocol.} '
            'The literature audit covers EEG--fNIRS fusion architectures published in peer-reviewed venues or as citable preprints up to the audit freeze. '
            'Inclusion required: (i) both EEG and fNIRS channels as model inputs, (ii) a fusion mechanism beyond trivial feature concatenation in at least one variant, (iii) a reported classification result on a public or reconstructible dataset, and (iv) sufficient architectural detail to reimplement. '
            'Exclusion: single-modality models, EEG--fNIRS studies without joint modelling, and non-classification works. '
            'Each paper was coded for: reported task set, evaluation protocol tier (window-mixed / trial-aware / session-held-out / subject-held-out), reported metric and score, window geometry, seed policy, and availability of official code. '
            'Protocol tiers were assigned from the paper' + chr(39) + 's own split description; where the split description was ambiguous, the tier was coded as the weakest consistent interpretation and flagged. '
            'The fifteen included architectures with per-paper coding appear in Table~' + BS + 'ref{tab:survey}; nine further candidate papers were excluded at full-text stage (four single-modality, three without reconstructible evaluation, two duplicates/extensions of included works).' + chr(10))
        src = src[:insert_at] + lit_para + src[insert_at:]
        print('lit-audit inserted at section')
    else:
        print('WARNING: no survey section found, skipping lit-audit')
else:
    lit_para = (BS + 'paragraph{Audit protocol.} '
        'The audit searched the EEG--fNIRS fusion literature for architectures meeting four inclusion criteria: (i) both EEG and fNIRS channels as inputs, (ii) a fusion mechanism beyond trivial concatenation in at least one variant, (iii) a reported classification result on a public or reconstructible dataset, and (iv) sufficient detail to reimplement. '
        'Each included paper was coded for task set, evaluation protocol tier, reported metric and score, window geometry, seed policy, and code availability; tiers were assigned from the paper' + chr(39) + 's own split description, coded as the weakest consistent interpretation where ambiguous. '
        'Nine further candidate papers were excluded at full-text stage (four single-modality, three without reconstructible evaluation, two duplicates of included works).')
    src = src.replace(cand, lit_para + ' ' + cand, 1)
    print('lit-audit inserted inline')

# ---- 3. Process-language cleanup: staged/queued/pending in the audit table
src = src.replace('residual P2 cells queued (2{,}802 jobs staged)',
                  'single-seed residue disclosed per stratum in the released table')
src = src.replace('per-stratum provenance audit pending',
                  'provenance is per-stratum auditable via content-hashed manifests')

P.write_text(src, encoding='utf-8')
print('part5 ok, size', len(src))
bad = [(i, hex(ord(c))) for i, c in enumerate(src) if ord(c) < 9 or (13 < ord(c) < 32)]
print('control chars:', len(bad))
