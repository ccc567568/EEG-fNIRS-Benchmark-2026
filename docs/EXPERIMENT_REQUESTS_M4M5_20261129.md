# Experiment Requests — M4/M5 reviewer-blocking GPU work (2026-11-29)

Prerequisite reading: docs/EXPERIMENT_REQUESTS_REBUTTAL_20261127.md (R1 audit is
the pure-file prerequisite for M5 below — do R1 first if not done),
docs/EXPERIMENT_REQUESTS_GAPFILL_20261126.md. All GPU/discipline rules from
AGENTS.md apply unchanged: one GPU per task, CUDA_VISIBLE_DEVICES always,
trusted cards only, never touch foreign processes, frozen snapshot read-only,
smoke-first on one fold before any queue launch.

These two requests are the experiment-side blockers the reviewers named most
strongly. M5 is the single most important item of the rebuttal round.

---

## M5 [GPU, est. 60-120h] Session-isolated validation / fixed-epoch P2 sensitivity

Reviewer text: "P2 验证窗与训练同 session；HEFMI_P 上 100% 验证窗与训练窗
onset 距 ≤3s，早停因此对 session 泛化系统性乐观。至少在最强的正增益细胞
（MA/WG/HEFMI）上做 session-isolated validation 或固定 epoch 重训的敏感性
分析，量化头条增益的偏移。"

### Prerequisite

R1 file audit must have established per-family VAL-ISOLATED / VAL-CONTAMINATED
status. This experiment quantifies the effect size of the contamination R1
confirms; do not launch before R1's table exists.

### Design

Two tiers, in priority order. Tier A alone satisfies the reviewer; Tier B
strengthens the rebuttal.

**Tier A — fixed-epoch control (cheap, do first).**
Same frozen P2 splits (split_sha1 must match the frozen ledger exactly — this
is what makes pairing valid), same seeds, same everything, except: early
stopping DISABLED, train for exactly E epochs where E = the median best-epoch
of the corresponding frozen cell (read from frozen checkpoint metadata; fall
back to the family median if missing). This isolates the contribution of
early-stopping-on-contaminated-validation without perturbing the data budget.

**Tier B — session-isolated validation retrain.**
Regenerate P2 validation so that no validation window shares a session with
any training window. Constraint analysis first: datasetA/B have 3 sessions per
subject, so P2 test=1 session leaves 2 sessions; session-isolated validation
forces train=1 session + val=1 session, HALVING the training data. This
training-data reduction is itself part of the sensitivity story — report it,
do not silently absorb it. For ds007554 (3 sessions) same logic. For HEFMI
(2-3 sessions) check feasibility per cohort; where train would collapse below
one full session, mark the cell INFEASIBLE and fall back to Tier A only.

### Cell selection (headline, cost-bounded)

Positive-gain cells (the reviewer's named set) + negative controls:

| priority | model | task | why |
|---|---|---|---|
| 1 | early_concat | MA | strongest positive DiD family |
| 1 | caal_v2 | MA | positive + the dose-response outlier |
| 1 | he_m2nn / efnet_v2 | WG | positive-gain cognitive cell |
| 2 | cross_attn_v2 | HEFMI_P | clinical positive |
| 2 | early_concat | DSR | strongest negative cell (control direction) |
| 2 | early_concat | NBACK | negative cell (control direction) |

Seeds: the same 3 seeds as the frozen cell. Both arms per cell (fusion AND
own-EEG) — the headline quantity is the difference-in-gaps, so an arm without
its pair is worthless. Budget cap: 250 jobs total for Tier A + Tier B combined;
if the cap binds, drop priority-2 cells before cutting seeds.

### Ledger discipline (hard requirements)

- new run rows MUST carry: model, task, protocol=P2sessiso (Tier B) or
  P2fixedepoch (Tier A) — do NOT reuse protocol=P2, it would collide with the
  frozen universe; arm (multimodal / EEG_arm); seed; fold; split_sha1 of the
  frozen split they mirror; and a tag field m5_sensitivity=1
- write to the standard runs.jsonl on the executing host; analysis-side
  pairing happens downstream
- smoke first: one fold of one cell end-to-end, verify split_sha1 equality
  against the frozen artifact, then launch queues

### Deliverables

- runs.jsonl rows + per-cell summary CSV: m5_sensitivity_summary.csv with
  columns (model, task, arm, tier, seed, fold, participant, macro_f1, best_epoch)
- docs/M5_SENSITIVITY_REPORT.md: per-cell frozen-vs-tierA-vs-tierB comparison,
  the difference-in-gaps shift in pp, and the training-data-budget caveat for
  Tier B stated explicitly

---

## M4 [GPU, est. 40-90h] own-architecture fNIRS-only retrained arm

Reviewer text: "本文逻辑要求双臂对称……探针已显示 MA 上 fNIRS 承载解码……
则'融合在 MA 获益'很可能等价于'fNIRS-only 即可'。请补 fnirs_only 重训臂
（同一 harness，成本可控），否则 RQ1 与部署指南须改为'相对 EEG 臂'的限定
表述。"

### Design

Exact mirror of the existing eeg_only arm: same architecture, same harness,
same frozen P2 splits and seeds, but the EEG pathway zeroed/removed at input
instead of the fNIRS pathway. Implementation should parallel however eeg_only
is wired (input-masking or pathway ablation — match it exactly so the pair
eeg_only/fnirs_only is internally consistent). Add a modality=fnirs_only arm
flag; do not fork the harness.

### Cell selection (cost-bounded, paired interpretation first)

The scientific priority is cells where fusion beats the own-EEG arm — those
are the cells the reviewer says may collapse to "fNIRS-only suffices":

| priority | model | task |
|---|---|---|
| 1 | early_concat | MA |
| 1 | caal_v2 | MA |
| 1 | attn_fusion | MA |
| 2 | he_m2nn / efnet_v2 | WG |
| 2 | cross_attn_v2 | HEFMI_P |
| 3 | same models | MI (negative-control direction) |

3 seeds, same fold structure as the frozen cells. Budget cap: 200 jobs. Every
cell must reuse the frozen split_sha1 so the arm slots into the existing
pairing discipline.

### Deliverables

- runs.jsonl rows with arm=fnirs_only, tag m4_fnirs_arm=1
- m4_fnirs_arm_summary.csv (same schema as M5)
- docs/M4_FNIRS_ARM_REPORT.md answering, per cell: does fnirs_only alone match
  the fusion arm's macro-F1 within participant-bootstrap noise? The three-way
  ordering fusion vs eeg_only vs fnirs_only IS the rebuttal table.

---

## Coordination notes

- If M5 and M4 compete for the same cards, M5 Tier A first, then M4
  priority-1, then M5 Tier B.
- Neither experiment touches the frozen snapshot; all outputs are additive.
- If network to czc26/amax is still degraded, run smoke tests locally on the
  4060 Ti (CPU-sized single folds) to validate the harness changes, and queue
  the bulk when connectivity returns — do NOT improvise bulk runs locally.
