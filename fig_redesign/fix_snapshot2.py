"""Second batch: purge remaining moving-target language in archival voice."""
BS = chr(92)

REPLACEMENTS = [
    # decision guide
    (
        'Read as engineering evidence, the snapshot supports concrete guidance.',
        'Read as engineering evidence, the frozen evidence base supports concrete guidance.'
    ),
    # the diary paragraph: rewrite provenance in archival voice
    (
        'Two audit queues have landed since the snapshot boundary---the DSR same-fold dual-arm set '
        '(312 jobs over 78 frozen splits) and the MA blocked label-shuffle null (42 jobs; two folds '
        'have no label-changing permutation and are excluded)---while the DS7 time-matched controls '
        'that would decide whether the activity/rest sub-tasks can leave the evaluation-shortcut '
        'category remain staged pending release.',
        'The frozen ledger includes two purpose-built audit sets---the DSR same-fold dual-arm set '
        '(312 jobs over 78 frozen splits) and the MA blocked label-shuffle null (42 jobs; two folds '
        'have no label-changing permutation and are excluded). The DS7 time-matched controls that '
        'would decide whether the activity/rest sub-tasks can leave the evaluation-shortcut category '
        'have not been run and remain future work.'
    ),
    # figA1 caption
    (
        "these curves describe the current snapshot's measured behaviour rather than a cross-model ranking",
        'these curves describe measured behaviour in the frozen ledger rather than a cross-model ranking'
    ),
    # per-task appendix
    (
        'All values are snapshot records; empty cells mean no admitted runs in that stratum.',
        'All values are frozen-ledger records; empty cells mean no admitted runs in that stratum.'
    ),
    # wilcoxon appendix
    (
        'protocol--reference cells in the snapshot (two-sided, Pratt zero-handling;',
        'protocol--reference cells in the frozen ledger (two-sided, Pratt zero-handling;'
    ),
]

for path in ['/mnt/d/EEG-fNIRS/manuscript/main.tex', '/mnt/d/EEG-fNIRS/manuscript/main_if.tex']:
    src = open(path, encoding='utf-8').read()
    n_applied = 0
    for old, new in REPLACEMENTS:
        if old in src:
            src = src.replace(old, new)
            n_applied += 1
        else:
            print(path.split('/')[-1], 'MISS:', old[:64])
    open(path, 'w', encoding='utf-8').write(src)
    # residual scan: count snapshot occurrences outside openalex uses
    resid = 0
    pos = 0
    while True:
        i = src.find('snapshot', pos)
        if i < 0:
            break
        ctx = src[max(0, i - 40):i + 40]
        if '2026-11-16' not in ctx and 'works index' not in ctx:
            resid += 1
            print('  residual:', ctx.replace(chr(10), ' ')[:78])
        pos = i + 1
    print(path.split('/')[-1], ': applied', n_applied, '| residuals:', resid)
