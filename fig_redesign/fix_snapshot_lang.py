"""Purge moving-target 'snapshot' language from main.tex and main_if.tex.

Keep only the legitimate OpenAlex query-snapshot provenance (bibliometric method).
"""

REPLACEMENTS = [
    # 1. DeepSyncNet drift narrative (M1's flagged evidence) -> archival coverage-confound point
    (
        'DeepSyncNet illustrates the point---its earlier leading P2 mean fell from 0.62 to 0.54 as new '
        'strata entered the snapshot, while retaining the widest upper tail in the matrix; the headline '
        'value was partly a coverage statement.',
        'DeepSyncNet illustrates the point: it retains the widest upper tail in the matrix, and its mean '
        'is computed over a different task coverage than most candidates---a headline value is partly a '
        'coverage statement.'
    ),
    # 2. E4 moving-target
    (
        'For E4, the snapshot now holds 30 split-matched contrasts',
        'For E4, the frozen ledger holds 30 split-matched contrasts'
    ),
    # 3. coverage captions
    (
        'missing cells are strata with no admitted records at the snapshot boundary',
        'missing cells are strata with no admitted records in the frozen ledger'
    ),
    (
        'coverage at the snapshot boundary:',
        'coverage in the frozen ledger:'
    ),
    # 4. checklist table caption
    (
        'Statuses are marked faithfully for the snapshot:',
        'Statuses are marked faithfully for the frozen evidence base:'
    ),
    # 5. cost table caption
    (
        '(snapshot rows-weighted means)',
        '(frozen-ledger rows-weighted means)'
    ),
    # 6. audit probes
    (
        'Each P2 job in the snapshot carries',
        'Each P2 job in the frozen ledger carries'
    ),
    # 7. frozen snapshot oxymoron
    (
        'over the frozen snapshot',
        'over the frozen ledger'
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
            print(path.split('/')[-1], 'MISS:', old[:60])
    open(path, 'w', encoding='utf-8').write(src)
    # count remaining 'snapshot' excluding the OpenAlex provenance use
    remaining = src.count('snapshot') - src.count('snapshot 2026-11-16')
    print(path.split('/')[-1], ': applied', n_applied, '| remaining non-OpenAlex snapshot:', remaining)
