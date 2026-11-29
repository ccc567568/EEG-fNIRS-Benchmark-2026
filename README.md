# EEG–fNIRS Fusion Benchmark — Frozen Evidence Base

Release artifact for:
**"When Does EEG–fNIRS Fusion Help? A Multi-Dataset Benchmark of Modality Gains,
Evaluation Protocols, and Prediction Reliability"**

The manuscript itself is distributed separately (arXiv); this repository carries the code and results behind every claim; the frozen result ledger itself is distributed separately (see below).

## Frozen evidence base

All headline numbers in the paper are recomputed from one frozen artifact:

| file | content |
|---|---|
| artifact | content | distribution |
|---|---|---|
| `frozen_admitted.jsonl.gz` | 181,236 admitted unique result records (the single frozen ledger) | Zenodo archive, DOI pending — the analysis tables in `analysis/` below are all derived from it and are included here |
| `reconciliation_summary.json` | measured admission decomposition: 242,229 raw lines → 181,236 admitted (Table II / reconciliation figure) | same |
| `superseded_collisions.jsonl.gz` | the 8,613 cross-host divergent-collision records adjudicated out, with the surviving sibling identity for each | same |

Admission rules (deterministic): a record is admitted only when it carries valid
finite test metrics, a completed training checkpoint, and a clean early-stop
provenance chain; exact within-host duplicates, cross-host same-score duplicates,
and adjudicated cross-host divergent collisions are removed as measured in
`reconciliation_summary.json`.

## Claim → artifact → script index

| headline claim | n | artifact | generating analysis |
|---|---|---|---|
| zero strata beat both references under any correction | 189 dual-complete strata | `analysis/frozen_dual_reference.csv` | `scripts/compute_review_stats.py` |
| median fusion − own-EEG-arm gain +0.7pp (P2) | 149 exactly paired strata | `analysis/frozen_own_eeg_p2.csv` | `scripts/compute_review_stats.py` |
| window-mixed inflation difference-in-gaps +5.4pp median | 178 paired cells | `analysis/frozen_inflation_cells.csv` | `scripts/compute_review_stats.py` |
| dose-response: window-level recipes inflate 17–25pp faster; CAAL-v2 an order of magnitude less sensitive | 2,088 hash-verified pairs | `analysis/e2_owneeg_doseresponse.csv` | E2 table script (`analysis/insert_e2_ledger_tables.py` in the full working tree) |
| E4 pairing shuffle null | 30 split-matched contrasts | `analysis/E4_effects.csv` | `scripts/compute_review_stats.py` |
| screening association is coupling-induced, not a deployable rule | rho 0.386 vs null mean 0.549 | `analysis/frozen_screening.csv`, `analysis/frozen_screening_stats.json` | `scripts/compute_screening_stats.py` |
| parameter-count asymmetry of the two arms | median ratio 2.25× | `analysis/frozen_param_counts.csv` | `scripts/compute_review_stats.py` |
| participant-paired test census | full table | `analysis/participant_tests.csv` | `scripts/compute_review_stats.py` |
| stratum universe | 2,692 strata | `analysis/stratum_inventory.csv` | `scripts/rebuild_stratum_frozen.py` (deterministic rebuild from the frozen ledger) |

Every figure in the paper is regenerated from these artifacts by the scripts in
`scripts/` and `fig_redesign/`; the figure PDFs as compiled are in `figures/`.

## Directory layout

```
analysis/             frozen analysis tables (CSV/JSON) feeding every table/figure
scripts/              figure generation + statistics + inventory rebuild scripts
fig_redesign/         redesigned figure generators (matrices, flow diagram)
figures/              the 30 figure assets referenced in the manuscript
docs/                 experiment-request and revision-status documents of record
```

## Benchmark harness and split artifacts (added 2026-11-29)

| path | content |
|---|---|
| `bench/splits.tar.gz` | 8,640 frozen split JSONs (tarred) keyed by fold/seed/protocol — the `split_sha1` pairing keys referenced throughout the ledger |
| `bench/gen_matrix.py`, `bench/build_v7_queues.py` | the deterministic queue/config generators — the full per-job config corpus (142k YAMLs across execution-host-specific directories) is regenerable from these plus the frozen seeds, and is not inlined for size |
| `harness_src/data/` | the exact dataset loading / scaling / split-construction code (`dataset.py`, `splits.py`, `build_ds007554.py`, `build_tuberlin_fast.py`) that produced the benchmark inputs — the source of every preprocessing fact in the preprocessing table of the paper |
| `harness_src/train/` | `train_teacher.py` / `train_student.py` — the training harness. train_teacher.py.bak_m5_20261129 is the exact frozen-generation version; the un-suffixed file additionally carries the M5 sensitivity flags added after freezing (fixed-epoch control, row tags) and is behaviorally identical for frozen protocols |

## What this release still does not contain

1. raw per-host ledger exports (pre-admission) for independent verification of
   the admission arithmetic — large; can be added on request or in a Zenodo
   versioned upload
2. the full 142k per-job YAML config corpus (see generator note above)
3. the processed npz datasets themselves — these derive from public sources
   (Shin'17/'18 hybrid-BCI collections, TU-Berlin cognitive set, OpenNeuro
   ds007554, HEFMI-ICH) and the build scripts in `harness_src/data/` document
   the exact transformation chain
