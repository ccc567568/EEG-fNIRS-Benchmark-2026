"""Final-form rewrite, part 1: abstract, ledger/evidence paragraph, date purge.
Byte-precise replacements on main.tex. Run once; verify zero control chars after.
"""
from pathlib import Path

P = Path(r'/mnt/d/EEG-fNIRS/manuscript/main.tex')
src = P.read_bytes().decode('utf-8')

def rep(old, new, count=1):
    global src
    assert old in src, 'ANCHOR MISSING: ' + old[:90]
    src = src.replace(old, new, count)

# ---------------------------------------------------------------- abstract
old_abs_start = src.index('Adding a second neural measurement modality')
old_abs_end = src.index('\\end{abstract}')
old_abs = src[old_abs_start:old_abs_end]

new_abs = r"""Adding a second neural measurement modality does not by itself establish a decoding advantage, yet most published EEG--fNIRS fusion results are reported against no single-modality reference, under evaluation units that leak, or both. This benchmark asks when fusion provides additional predictive value, and whether the answer survives session-held-out test evaluation. We organise four public data sources, seventeen task definitions (ten independent task sets; the dependency structure among derived views is documented), and 29 model configurations into a declarative model$\times$task$\times$protocol$\times$seed matrix, frozen as a single adjudicated ledger of 181{,}236 unique result records (${\approx}$3.9k measured GPU-hours, one GPU per job) from which every figure and statistic in this paper is recomputed. All comparisons pool scores within participant and pair on exact code signature, fold, seed, and test split. Three findings recur. First, window-mixed evaluation inflates fusion scores far beyond the data's own EEG baseline, and the inflation is causal and architecture-specific: across the 178 model$\times$task cells observed under both protocols (excluding the four clock-solvable ds007554 views), the median paired difference-in-gaps between fusion and identical-architecture EEG arms is $+5.4$pp (122/178 positive, Wilcoxon $p{\approx}2{\times}10^{-14}$; cluster-robust mean $+9.0$pp, 95\% CI $[+3.5,13.9]$), and under controlled same-trial dependency injection at fixed test instances the three window-level fusion recipes inflate $17$--$25$pp faster than their own EEG arms while the channels-input CAAL-v2 architecture is an order of magnitude less sensitive. Second, under session-held-out evaluation the fusion advantage is small, task-dependent, and reference-dependent: the median gain over a model's own EEG arm is $+0.7$pp across 149 exactly paired strata (positive on motor-execution/imagery and clinical tasks, negative on DSR/$n$-back), and across 189 strata in which a candidate is paired against \emph{both} independent references on identical folds, no stratum significantly beats both---a null that is informative at the literature's scale (median detectable effect 9.9pp) but underpowered below ${\approx}$5pp. Third, high scores frequently certify something other than decoding: probe ablations are cheap for most candidates, constant predictions saturate entire strata, and on the ds007554 activity/rest views a single onset-time threshold classifies every held-out subject perfectly. A natural screening rule for predicting when fusion helps---positive gain where the two single-modality references are competitive---does not survive validation: its apparent accuracy is explained by shared-reference algebra, and we report it as a cautionary negative result rather than a design rule. The practical output is conditional: a fusion benefit is reportable only together with its reference modality, task, held-out unit, and prediction-behaviour diagnostics.
"""

src = src[:old_abs_start] + new_abs + src[old_abs_end:]

# ---------------------------------------------------------------- date on title page
rep(r'\date{Working draft, 25 November 2026; final merged ledger}', r'\date{}')

# ---------------------------------------------------------------- ledger boundary paragraph -> archival frozen-evidence statement
old_ledger_start = src.index('\\paragraph{Ledger boundary.}')
old_ledger_end = src.index('\\paragraph{Cost attributes.}') if '\\paragraph{Cost attributes.}' in src else None
# find the end of the ledger paragraph: next \paragraph or section-like token
tail = src[old_ledger_start:]
import re as _re
m = _re.search(r'\n\\(paragraph|subsection|section|draftfigure|begin\{table\})', tail[len('\\paragraph{Ledger boundary.}') + 1:])
assert m, 'cannot find end of ledger paragraph'
old_ledger_end = old_ledger_start + len('\\paragraph{Ledger boundary.}') + 1 + m.start()

new_ledger = r"""\paragraph{Frozen evidence base.} Every number in this paper is recomputed from a single frozen evidence base (\texttt{data/frozen\_final/}). The raw experiment logs of the four execution hosts (amax-lx, czc26, seeta, local; 242{,}229 ledger lines) were consolidated deterministically: records are admitted only when they carry valid finite test metrics, a completed training checkpoint, and a clean early-stopping trace; pre-audit implementation generations are archived separately and never enter the analysis. Where two hosts recorded the same semantic experiment (identical dataset, task, protocol, model, arm, dependency dose, pairing condition, participant, fold, and seed), a pre-registered adjudication selects one record---preferring the frozen final code signature, then complete instrumentation, then the host canonical for that input family---and the superseded records are preserved verbatim in \texttt{superseded\_collisions.jsonl.gz} rather than deleted. This yields \textbf{181{,}236 unique admitted records}. The adjudication is demonstrably inert: recomputing the own-EEG-arm analyses under the opposite host preference changes no stratum's sign and shifts no stratum mean by more than $0.009$pp. All split artefacts are content-hashed (\texttt{split\_sha1}); paired comparisons in this paper accept a pair only when the hash certifies identical train/validation/test instances. Compute accounting is wall-clock, one GPU per job: instrumented timings cover 3{,}439.3 GPU-hours of completed jobs in the archived accounting plus the subsequently completed gap-fill, dose-response, and permutation-control campaigns (16{,}274 further jobs), a measured total of ${\approx}$3.9k GPU-hours excluding untimed and failed-run burn. Declared-but-unrun cells (capacity sweep, label-shuffle extension, seed-fill lanes) are future work and appear in no denominator; voided and deprecated queues are accounted for in the supplement's campaign ledger (Table~\ref{tab:ledger}).

"""
src = src[:old_ledger_start] + new_ledger + src[old_ledger_end:]

P.write_bytes(src.encode('utf-8'))
print('part1 ok, new size', len(src))
# control-char scan
bad = [(i, hex(ord(c))) for i, c in enumerate(src) if ord(c) < 9 or (13 < ord(c) < 32)]
print('control chars:', len(bad))
