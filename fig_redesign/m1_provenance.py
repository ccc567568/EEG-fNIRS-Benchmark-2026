"""Rewrite the claim->artifact provenance sentences to reference frozen artifacts
and the public repository. Bounded precisely to the provenance sentence group."""
BS = chr(92)

def patch(path):
    src = open(path, encoding='utf-8').read()

    startmark = 'Each headline claim is anchored to a checkable artifact in the released package:'
    start = src.find(startmark)
    if start < 0:
        # IF may still have the pre-patch opener
        startmark = 'Each headline claim in this revision is anchored to a checkable artifact under ' + BS + 'texttt{bench/audit' + BS + '_20261122/}:'
        start = src.find(startmark)
    assert start > 0, 'provenance start not found'

    endmark = BS + 'texttt{bench/audit' + BS + '_20261122/README.md}.'
    end = src.find(endmark, start)
    assert end > start, ('endmark not found', start)
    end += len(endmark)

    # safety: span must be short
    assert end - start < 3000, ('span too large', end - start)

    new_text = (
        'Each headline claim is anchored to a checkable artifact in the released package '
        '(' + BS + 'url{https://github.com/ccc567568/DyGFN}): all records to '
        '' + BS + 'texttt{data/frozen' + BS + '_final/frozen' + BS + '_admitted.jsonl.gz} (181{,}236 admitted records) with the '
        'measured admission decomposition in ' + BS + 'texttt{reconciliation' + BS + '_summary.json} '
        '(Table~' + BS + 'ref{tab:ledger}, Figure~' + BS + 'ref{fig:reconcile}); the stratum universe to '
        '' + BS + 'texttt{analysis/stratum' + BS + '_inventory.csv} (2{,}692 strata, rebuilt deterministically from the frozen ledger); '
        'the dual-reference analysis to ' + BS + 'texttt{analysis/frozen' + BS + '_dual' + BS + '_reference.csv} (189 dual-complete strata); '
        'the own-EEG-arm pairing to ' + BS + 'texttt{analysis/frozen' + BS + '_own' + BS + '_eeg' + BS + '_p2.csv} (149 exactly paired strata); '
        'the protocol-inflation cells to ' + BS + 'texttt{analysis/frozen' + BS + '_inflation' + BS + '_cells.csv} (178 paired cells); '
        'the screening analysis to ' + BS + 'texttt{analysis/frozen' + BS + '_screening.csv}; '
        'and every figure to its generating script under ' + BS + 'texttt{scripts/} and ' + BS + 'texttt{fig' + BS + '_redesign/}.'
    )
    src = src[:start] + new_text + src[end:]

    # neutralize internal reconcile-doc path in queue-table caption
    old_rec = 'Voided and closed rows are resolved by decision documented in ' + BS + 'texttt{docs/BENCH' + BS + '_RECONCILE' + BS + '_20261122.md};'
    new_rec = 'Voided and closed rows are resolved by decision documented in the released reconciliation notes;'
    if old_rec in src:
        src = src.replace(old_rec, new_rec, 1)
    else:
        print(path, 'note: reconcile-doc anchor absent')

    open(path, 'w', encoding='utf-8').write(src)
    print(path.split('/')[-1], ': provenance rewritten')

for p in ['/mnt/d/EEG-fNIRS/manuscript/main.tex', '/mnt/d/EEG-fNIRS/manuscript/main_if.tex']:
    patch(p)
