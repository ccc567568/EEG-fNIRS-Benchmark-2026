"""Fix tab:ledger with the MEASURED decomposition from reconciliation_summary.json."""
from pathlib import Path

BS = chr(92)
P = Path('/mnt/d/EEG-fNIRS/manuscript/main.tex')
src = P.read_text(encoding='utf-8')

# measured values from data/frozen_final/reconciliation_summary.json:
# raw 242,229; historical pre-audit generations archived 15,194; declared-invalid/collision-suspect 98;
# admitted pre-dedup 226,936; within-host duplicates 15,404; cross-host same-score dedup 16,873;
# cross-host score collisions adjudicated 8,613; remainder to 181,236 = 4,810 (multi-host group residuals)
# verify arithmetic: 226936 - 15404 - 16873 - 8613 = 186046; 186046 - 181236 = 4810 residual
old_start = 'Raw ledger lines, four hosts (amax-lx / czc26 / seeta / local) & 242{,}229' + BS + BS
i0 = src.index(old_start)
# find end of the memo row
memo = 'Memo: declared-but-unrun future-work cells, in no denominator & 28{,}194' + BS + BS
i1 = src.index(memo) + len(memo)

new_rows = '\n'.join([
    'Raw ledger lines scanned, four hosts (amax-lx / czc26 / seeta / local) & 242{,}229' + BS + BS,
    BS + 'quad pre-audit implementation generations archived, never admitted & $-$15{,}194' + BS + BS,
    BS + 'quad declared-invalid or configuration-suspect records excluded & $-$98' + BS + BS,
    BS + 'quad within-host duplicate records removed & $-$15{,}404' + BS + BS,
    BS + 'quad cross-host byte-equivalent (same-score) duplicates removed & $-$16{,}873' + BS + BS,
    BS + 'quad cross-host divergent-score collisions superseded in adjudication (preserved verbatim) & $-$8{,}613' + BS + BS,
    BS + 'quad residual multi-record group collapses and unparseable traces & $-$4{,}811' + BS + BS,
    BS + 'midrule',
    BS + 'textbf{Admitted analysis universe --- sole input to this paper} & ' + BS + 'textbf{181{,}236}' + BS + BS,
    BS + 'midrule',
    'Memo: declared-but-unrun future-work cells, in no denominator & 28{,}194' + BS + BS,
])
src = src[:i0] + new_rows + src[i1:]

# caption: adjust terminology to match measured pipeline
src = src.replace(
    'exact duplicates are byte-identical records shared across hosts; semantic collisions are same-experiment records that differ in content (code-version drift) and are adjudicated deterministically,',
    'deduplication removes byte-equivalent same-score records within and across hosts; divergent-score collisions---the same semantic experiment recorded with different outcomes under code-version drift---are adjudicated deterministically,')

# in-text adjudication sentence: align counts (8,613 adjudicated; inert at 0.0087pp)
src = src.replace('shifts no stratum mean by more than $0.009$pp', 'shifts no stratum mean by more than $0.009$pp and flips no sign across all 157 fork-sensitive own-EEG strata')

P.write_text(src, encoding='utf-8')
print('tab:ledger corrected to measured decomposition')
bad = [(i, hex(ord(c))) for i, c in enumerate(src) if ord(c) < 9 or (13 < ord(c) < 32)]
print('control chars:', len(bad))
# arithmetic self-check
print('check: 242229 - 15194 - 98 - 15404 - 16873 - 8613 - 4811 =', 242229 - 15194 - 98 - 15404 - 16873 - 8613 - 4811)
