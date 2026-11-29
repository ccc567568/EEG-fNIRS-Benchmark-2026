"""M1 patch package: insert reconciliation flow figure, purge residual process
language, neutralize host-internal details in main text, add release URL."""
BS = chr(92)

def patch(path):
    src = open(path, encoding='utf-8').read()
    n = 0

    # 1. insert reconciliation flow figure right after the ledger table
    anchor = BS + 'end{table}'
    i = src.find(BS + 'label{tab:ledger}')
    assert i > 0
    j = src.find(anchor, i) + len(anchor)
    figblock = ("\n\n" + BS + "draftfigure{fig_reconcile_flow.pdf}{Reconciliation flow of the frozen "
        "evidence base. Left: deterministic admission funnel from 242{,}229 raw ledger lines to the "
        "181{,}236 unique admitted records (measured decomposition; rows sum exactly). Right: the analysis "
        "universes drawn from the admitted ledger, with the figures and tables each one feeds. No figure, "
        "table, or headline number uses the raw or pre-admission universes; declared-but-unrun cells enter "
        "no denominator.}" + BS + "label{fig:reconcile}}")
    if 'fig_reconcile_flow.pdf' not in src:
        src = src[:j] + figblock + src[j:]
        n += 1

    # 2. lost-to-checkpoint-deletion progressive language -> archival absence statement
    old_lost = ('This is single-cell descriptive evidence: the planned DeepSyncNet$' + BS + 'times$WG control '
        'cell was lost to third-party checkpoint deletion on the shared host, and extending the '
        '(checkpoint-only, inexpensive) perturbation harness across the registry remains a declared future cell')
    new_lost = ('This is single-cell descriptive evidence: the DeepSyncNet$' + BS + 'times$WG control cell is not '
        'part of the frozen evidence base, and extending the (checkpoint-only, inexpensive) perturbation '
        'harness across the registry remains future work')
    if old_lost in src:
        src = src.replace(old_lost, new_lost, 1)
        n += 1
    else:
        print(path, 'MISS lost-cell anchor')

    # 3. internal dated audit paths -> release-oriented artifact language
    old_audit = 'Each headline claim in this revision is anchored to a checkable artifact under ' + BS + 'texttt{bench/audit' + BS + '_20261122/}:'
    new_audit = 'Each headline claim is anchored to a checkable artifact in the released package:'
    if old_audit in src:
        src = src.replace(old_audit, new_audit, 1)
        n += 1
    else:
        print(path, 'MISS audit-path anchor')

    # 4. host names in the ledger table row -> generic
    old_hosts = 'Raw ledger lines scanned, four hosts (amax-lx / czc26 / seeta / local) & 242{,}229' + BS + BS
    new_hosts = 'Raw ledger lines scanned, four execution hosts & 242{,}229' + BS + BS
    if old_hosts in src:
        src = src.replace(old_hosts, new_hosts, 1)
        n += 1
    else:
        print(path, 'MISS ledger-hosts anchor')

    # 5. frozen-evidence paragraph host list -> generic
    old_h2 = 'The raw experiment logs of the four execution hosts (amax-lx, czc26, seeta, local; 242{,}229 ledger lines)'
    new_h2 = 'The raw experiment logs of the four execution hosts (242{,}229 ledger lines)'
    if old_h2 in src:
        src = src.replace(old_h2, new_h2, 1)
        n += 1
    else:
        print(path, 'MISS frozen-hosts anchor')

    open(path, 'w', encoding='utf-8').write(src)
    print(path.split('/')[-1], ': applied', n, 'patches')

for p in ['/mnt/d/EEG-fNIRS/manuscript/main.tex', '/mnt/d/EEG-fNIRS/manuscript/main_if.tex']:
    patch(p)
