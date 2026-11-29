"""Final cleanup patch: queue-table archival caption + residual process language."""
from pathlib import Path

BS = chr(92)
P = Path('/mnt/d/EEG-fNIRS/manuscript/main.tex')
src = P.read_text(encoding='utf-8')

def rep(old, new):
    global src
    assert old in src, 'MISSING: ' + old[:80]
    src = src.replace(old, new, 1)

# 1. queue table caption -> archival, reflect completed campaigns
old_cap = ('Experiment-queue ledger at the final boundary (25 November 2026). `Declared' + chr(39) + ' counts jobs in the queue file. Closed rows are resolved by decision documented in '
           + BS + 'texttt{docs/BENCH' + BS + '_RECONCILE' + BS + '_20261122.md}; hold rows await the gate conditions in '
           + BS + 'texttt{bench/audit' + BS + '_20261122/README.md}. Completed jobs land in the merged ledger after host pull and dedup.}')
new_cap = ('Experiment-campaign ledger of the frozen evidence base. All GPU campaigns are complete: the G gap-fill batch (12{,}005 jobs), the E2/R2 dose--response batch (3{,}132), the CAAL-v2 extension (1{,}044), the R4 permutation nulls (95), and the deepsync tail (147) are fully closed; the legacy state' + BS + '_g1 lane closed with two permanent failures (the own-EEG DyGFN-v2 NBACK cells documented in the supplement). Voided and closed rows are resolved by decision documented in '
           + BS + 'texttt{docs/BENCH' + BS + '_RECONCILE' + BS + '_20261122.md}; declared-but-unrun cells are future work and enter no denominator.}')
rep(old_cap, new_cap)

# 2. compute accounting -> archival
rep('instrumented timings cover 3{,}439.3 GPU-hours of completed jobs in the archived accounting plus the subsequently completed gap-fill, dose-response, and permutation-control campaigns (16{,}274 further jobs), a measured total of ${' + BS + 'approx}$3.9k GPU-hours excluding untimed and failed-run burn.',
    'instrumented wall-clock timings over all completed campaigns (the gap-fill, dose-response, and permutation-control batches adding 16{,}274 jobs beyond the archived baseline of 3{,}439.3 GPU-hours) give a measured total of $' + BS + 'approx$3.9k GPU-hours, excluding untimed and failed-run burn; we report the measured figure rather than an estimate of total spend.')

# 3. artifact provenance date -> archival
rep('(' + BS + 'texttt{analysis/stratum' + BS + '_inventory.csv}, rebuilt 25 November 2026)',
    '(' + BS + 'texttt{analysis/stratum' + BS + '_inventory.csv}, frozen with the release)')

P.write_text(src, encoding='utf-8')
print('cleanup ok')
bad = [(i, hex(ord(c))) for i, c in enumerate(src) if ord(c) < 9 or (13 < ord(c) < 32)]
print('control chars:', len(bad))
for pat in ['25 November', 'subsequently completed', 'Working draft']:
    n = src.count(pat)
    if n:
        print('residual:', repr(pat), n)
print('scan done')
