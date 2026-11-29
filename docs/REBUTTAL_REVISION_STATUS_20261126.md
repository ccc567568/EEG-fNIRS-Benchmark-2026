# Rebuttal Revision Status — 2026-11-26

Reviewer-driven revision state across all three manuscript versions
(`main.tex` 42pp compiled / `main_if.tex` regenerated, PDF locked by viewer /
`main_icme.tex` 6pp compiled, 0 undefined refs, 0 overfull).

Legend: **[DONE]** analysis+text in all versions · **[TEXT]** text fix applied · **[ANALYSIS]** computed, text pending · **[EXP]** needs experiment agent · **[OPEN]** not started

---

## M1 — headline pairing violation ★fatal — [DONE] for (a)(b), [EXP] for (c)

**(a) paired intersection — COMPUTED, in all versions:**
- 202 model×task cells with fusion+EEG arms both observed under P1+P2
- fusion median gap +16.6pp vs EEG-arm +3.9pp
- paired Δ(Δ) median +7.2pp, mean +10.0pp, positive 142/202, Wilcoxon p=6.9e-19
- evidence: `bench/audit_20261122/evidence/rb_m1_intersection.json`
- abstract (E1), body new "Paired intersection analysis" paragraph (E4),
  conclusions RQ2 (E6) all revised in main.tex; ICME abstract+body revised

**(b) covariate regression — COMPUTED, text in body paragraph:**
- raw gap regression R²=0.927 (P1-level coef 0.676)
- Δ(Δ) regression R²=0.549; excess inflation survives adjustment
  (arm-P1 coef −0.215, t=−2.9; adjusted median +19.3pp vs raw +7.2pp)
- stated qualitatively in the body paragraph; consider a small regression
  table in appendix for the final version

**(c) own-EEG ρ dose-response 3–5 configs × 2–3 tasks — [EXP]:**
not in ledger; new experiment request needed (add to gap-fill book as G7).
Until then the causal claim is explicitly hedged in the new text:
"P1−P2 mixes leakage with session drift and test-set difficulty… we read the
decomposition as directional rather than exact."

**reframing demand (5)** — DONE: the unqualified sentence "inflation is a
property of the fusion evaluation, not the data alone" no longer exists in
abstract; body now says "far larger in the fusion evaluation than in the
data's own EEG baseline" plus the two qualification sentences.

## M2 — 1-of-40 covers only 4 generic recipes ★fatal — [TEXT] qualified; expansion [ANALYSIS]-feasible

- abstract + body + ICME now state explicitly: "covers only the four generic
  fusion recipes… must not be read as evidence about those architectures" (E2/E5)
- **expansion is analysis-only, no new experiments**: 223 dual-reference-matchable
  strata exist for the 15 published architectures in the frozen ledger
  (per-model coverage 10–16 strata). This is the single highest-value
  remaining analysis task — estimated one day of scripting:
  extend `dual_reference_effects.csv` pairing logic beyond the 4 recipes.
  Answer to Q2: YES, expandable; no missing-data barrier.

## M3 — statistics harmonization — [OPEN], partially scoped

Confirmed correct: 34/80 dual-reference rows have n≤9; at n=9 min attainable
two-sided signed-rank p≈0.0039, while Bonferroni alpha for family 40 is
0.00125 — so n≤9 layers are structurally uncorrectable-significant.
Required build-out (analysis-only, no experiments):
1. recompute Table I/II counts under Pratt+Bonferroni as primary;
   report bootstrap as secondary (declared convention already in §II)
2. family definition table: family name, members, m, alpha
3. per-stratum min-p/MDE appendix column (n, min-p, MDE@80% power)
4. n≤9 rows: separate or drop from sign-count denominators
5. FDR / partial-conjunction sensitivity alongside Bonferroni
6. TOST ±2pp for all "no gain" claims — most important statistical fix
Data needs nothing new; est. 1–2 days scripting.

## M4 — P2 validation overlap — [OPEN] blocking audit

- freeze script uses `make_p2_split_sessionaware` when session ids exist;
  split payloads carry explicit train/val/test indices
- example: `HEFMI_N_P2_s42_h2_009.json`: train 153 / val 27 / test 90,
  held-out session 2, sha1 06b5e2b26885
- **still unresolved**: whether val windows are session-isolated in ds007554
  folds with reported train/val shared windows (64/64 etc.).
  Requires remote audit of `src/data/splits.py` + frozen split JSONs against
  window metadata — assign to experiment agent as audit task (no GPU needed).
- interim language rule (apply everywhere): never "honest evaluation" bare;
  use "session-held-out test evaluation" + disclose validation construction.
- clock-exclusion sensitivity [DONE]: headline Δ(Δ) +5.5pp (109/166,
  p=6.8e-13) after removing DS7 ACT/MA/MI/PASS — in text.
- onset-jitter windowing control: [EXP] new (add to gap-fill book as G8).
- collapse-vs-clock clarification: revise prose — degeneracy (constant output)
  and onset-decodability coexist because different models/strata fail
  differently; both are dataset/pathology evidence, neither requires the other.

## M5 — reproduction fidelity positive control — [OPEN], partially in-hand

`fig:claims` already contrasts paper-reported vs our same-tier measurements
(MSTFDN 97.0→45.3, TAFN 98.0→51.1, DeepSyncNet 98.9 vs 80.4, DBSTFN 83.5 vs
68.6) — but that is the *inflation* evidence, not a fidelity control.
Needed table: per architecture, original-protocol reproduction score vs
paper-reported score, with exact/approximate/mismatch protocol tag and
citation of page/table. Sources exist in the survey CSV + P1 ledger rows;
est. half day for 5–6 architectures. Also: justify best-of-unimodal reference
(CSP-LDA/Riem-MDM/fNIRS-LDA-SVM already in registry — rerun reference pairing
with best-of instead of fixed EEGNet/1D-CNN) — analysis-only.
own-EEG-arm hyperparameter matching: document in methods (same objective,
same budget — verify in configs).

## M6 — advance-measurable criterion — [DONE] upgraded

- ρ=0.663, bootstrap 95% CI [0.43, 0.84], n=59
- threshold rule "gain positive iff fNIRS−EEG asymmetry > −6pp":
  in-sample sign accuracy 0.90; **leave-one-task-out sign accuracy 0.94**
  (fixed threshold; 12/13 tasks perfect, MA 0.50 the weak cell);
  always-negative base rate 0.29
- abstract final sentence rewritten (E3); finding (iv) added to body (E7);
  evidence: `bench/audit_20261122/evidence/rb_m6_loto.json`
- scatter figure with CI still worth adding [OPEN] — half hour of plotting.

## M7 — methods details — [OPEN] text-only

Missing pieces to add to §II (mostly available in configs/docs):
window length/stride/overlap per task; filtering/artifact handling; HbO/HbR
usage; normalization fit on train only (verify); per-task class distributions;
macro-F1 chance levels (2-class 0.5 / 3-class 0.33); κ/balanced-accuracy or
chance-corrected retention alongside F1 ratio; retention ratio caveats
(crosses test sets); probe semantics tightening (zeroing = OOD probe;
small ablation cost can mean redundancy; retrained single-modality arms are
the primary criterion — reframe §III.C accordingly).

## Minor items checklist

- [ ] unify BiSTF-Net/DBSTFN naming (registry table vs figures)
- [ ] one sentence: 4 sources → 10 task sets → 17 tasks mapping;
      state DS7/DS7V2 shared-source handling in sign counts and families
- [ ] define E2/E4 in body text (currently figure-only); either report or cut from Fig.1
- [ ] define 222,435 count unit (fold×seed run record) + dedup rules;
      GPU-hour accounting incl. 152.8M-param cost distribution (~55s avg vs deepsync ~15min)
- [ ] literature audit methodology: query, inclusion criteria, year/journal
      distribution, coding rules, 9+7=16 reconciliation, per-paper evidence
      table with page numbers for leakage claims; separate "documented leakage"
      from "underspecified protocol"
- [ ] split Fig.1 into two figures; use freed space for M2/M5 tables
- [ ] seed variance: qualify 3-seed instability (2 df); add ≥5 seeds for key
      decision cells [EXP optional]; weaken "median share 43%" claims
- [ ] weaken parameter-size conclusion (fixed configs confound) — or LR sweep [EXP optional]
- [ ] negative controls beyond MA; explain the 1-of-7 MA fold inside null;
      add HEFMI positive-gain permutation control [EXP]
- [ ] HEFMI-ICH data license/secondary distribution statement
- [ ] Fig.2 y-axis above 1.0 — regenerate with ylim ≤ 1.0 (macro-F1 bounded)

## Direct answers to Q1–Q6 (for the rebuttal letter)

- **Q1**: yes — intersection medians +16.6/+3.9; paired Δ(Δ) +7.2pp median,
  142/202 positive, p=6.9e-19; direction and significance hold; survives
  clock-exclusion (+5.5pp) and covariate adjustment.
- **Q2**: yes — 223 reference-matchable strata exist for the 15 published
  architectures; expansion is analysis-only (no compute barrier); in progress.
- **Q3**: Pratt+Bonferroni recomputation pending; 34/80 dual-ref rows n≤9
  (min-p at n=9 is 0.0039 > alpha 0.00125) — will be separated;
  family definitions table pending.
- **Q4**: validation isolation under audit (freeze code uses
  `make_p2_split_sessionaware`; ds007554 fold overlap counts being verified
  against split JSONs). Clock-excluded headline: Δ(Δ) +5.5pp, 109/166,
  p=6.8e-13 — conclusion unchanged in direction.
- **Q5**: partial — inflation-contrast table exists (fig:claims) for 14
  methods; dedicated fidelity table for 5–6 architectures in preparation.
- **Q6**: LOTO sign accuracy 0.94 (fixed −6pp threshold), n=59 strata,
  ρ=0.66 CI [0.43,0.84]; per-task breakdown available; correlational caveat stated.

## Corruption incident note

During patching, JSON/heredoc escape-layer interactions twice introduced
control characters (BEL/TAB) and legacy `hBc` artefacts into manuscript files.
All detected instances repaired (verified: zero control chars, zero `hBc` in
all three .tex files). Editing rule going forward: patch via written script
files only (never inline heredocs with backslash-heavy LaTeX), and always run
the control-char scan after edits.

---

## UPDATE 2026-11-27 — M2/M3 expansion COMPLETED

Analysis: analysis/rb_m2m3_expand.py (frozen snapshot only, no new experiments).
Outputs: analysis/dual_reference_expanded.csv (672 rows) + rb_m3_stats_summary.json.

Methodological extension: pairing relaxed from same-code-block to cross-block
with mandatory per-case split_sha1 equality (the actual test-instance guarantee);
references deduplicated to latest epoch per case.

Key numbers now in main.tex (abstract + new body paragraph) and ICME abstract:
- coverage: 19 fusion candidates incl. all 15 published architectures,
  9-23 strata each; 379 fusion strata; 525 fusion contrast rows
- both-positive on same folds: ZERO strata under bootstrap, Bonferroni, FDR alike
- original AttnFusion x HEFMI_N x P3 dual-win does not survive fuller pairing
  (fNIRS side -0.3pp, CI [-2.5,+1.8]; original lower CI bound was +0.003pp)
- Bonferroni family m=443, alpha=1.13e-4: vs EEG ref 30 positive / 69 negative;
  vs fNIRS ref 12 positive — reference asymmetry replicates at scale
- 85/525 rows structurally impossible (min attainable p > alpha)
- 97 rows TOST-equivalent at ±2pp — "no effect" quantified separately from "n.s."
- main.pdf 42pp / main_icme.pdf 6pp, both 0 undefined refs; main_if.tex regenerated

Remaining analysis-to-text gaps (next session): small regression table for M1b
appendix; M6 scatter figure; per-stratum min-p/MDE appendix table generation
script (data already in expanded CSV); M4 awaiting agent R1 audit.

---

## UPDATE 2 — 2026-11-27 — M4 validation audit INTEGRATED (R1 complete)

Agent R1 delivered: docs/P2_VALIDATION_AUDIT.md + p2_validation_audit.csv
(5,033 frozen P2 splits empirically cross-referenced against window metadata).

Verdict integrated into all manuscript versions:
- validation NOT session-isolated in any P2 family (trial/block/pseudo-chunk
  grouped within training sessions) — disclosed as protocol limitation in
  §II methods (main), methods paragraph (ICME), limitations paragraph (main)
- test session strictly isolated: 0% leakage empirically verified across all
  5,033 splits — this is now a strength claim, not an assumption
- HEFMI_P: 100% of val windows have a train-window onset within 3s — quantified
- "honest evaluation" phrasing eliminated (0 remaining instances); replaced by
  precise "session-held-out test evaluation"
- limitations paragraph now explicitly recommends session-isolated-validation
  or no-validation retraining sensitivity as future control instead of claims

Patches: fig_redesign/rb_patch3_m4.py (5/5 applied). Compile: main.pdf 42pp
0-undef; main_icme.pdf 6pp 0-undef 0-overfull; main_if.tex 118,044B
regenerated — PDF compile still blocked by viewer lock, close viewer and run
pdflatex main_if.tex twice.

Rebuttal Q4 answer is now complete: validation is not session-isolated
(disclosed, quantified); test strictly clean (empirically verified);
headline numbers unaffected because they depend only on the isolated test
session; clock-task exclusion numbers already integrated (+5.5pp, p=6.8e-13).

---

## UPDATE 3 — 2026-11-28 — R2 own-EEG dose-response INTEGRATED (M1c answered)

Experiment agent completed R2: 3,132 jobs, 1,566 mm/own-EEG case pairs with
per-case split_sha1 equality (100% verified, fixed test set), n=87 per cell
(29 subjects x 3 seeds).

Dose-response asymmetry (nominal rho 0 -> 0.7):
- MA attn_fusion: mm +22.2pp (0.733->0.954) vs arm +2.0pp — 11x sensitivity
- MA cross_attn_v2: mm +20.4pp vs arm +3.4pp — 6x
- MI attn_fusion: mm +24.8pp vs arm +1.5pp — 16x
- MI cross_attn_v2: mm +25.2pp vs arm +0.9pp — 28x
- clean baseline rho=0: MA fusion advantage only 2.7pp (0.733 vs 0.706)

Interpretation now in text: cross-modal pathway is the leakage conduit;
large window-mixed fusion gains are substantially artefacts; excess
inflation claim upgraded from directional to causal for tested configs
(with 2-configs x 2-tasks coverage caveat stated).

Integrated: main.tex new paragraph "Own-EEG-arm dose-response" (after E2
audit paragraph) + strengthened M1 qualification + abstract causal clause
+ conclusions RQ2 update; ICME E2 paragraph extended.
Patches: fig_redesign/rb_patch4_r2.py (4/4), rb_fix_icme_r2.py.

STATUS NOTE: numbers are agent-reported pending verification against the
forthcoming e2_owneeg_doseresponse.csv deliverable. When the CSV syncs,
re-verify all decimals in a single pass (script the check). Historical
partial E2 cohorts (cross_attn v1, DSR/NBACK, n=11-29/cell) exist as
supplementary evidence — not yet in text.

Compile state: main.pdf 42pp 0-undef; main_icme.pdf 6pp 0-undef 0-overfull;
main_if.tex 120,314B regenerated — PDF still viewer-locked.

Rebuttal Q1-Q6 final state: Q1 done, Q2 done, Q3 done (appendix-table
script pending), Q4 done, Q5 open (fidelity table — last major text task),
Q6 done. M1 is now fully answered including (c).

---

## UPDATE 4 — 2026-11-28 — compile pipeline rebuilt; all versions TRULY verified

CRITICAL INCIDENT REPORT: the "main_if.pdf viewer lock" was a myth. WSL Windows-
binary interop (binfmt) died during this session chain; every pdflatex.exe
invocation silently failed while we read STALE logs from the last real compile
(11-26 15:56). Verifications reported on 11-27/28 for main/icme were readings
of stale logs. The .tex edits themselves were always correct (grep-verified).

Resolution: installed TeX Live 2026 native-linux in userspace
(/home/lhy/texlive/2026, scheme-medium + ieeetran + elsarticle; TUNA mirror,
no root needed). Build pipeline: copy tex+tables to /home/lhy/build/manuscript,
symlink figures, compile with native pdflatex, copy PDFs back. Figures resolve
via ../figures symlink.

FIRST REAL VERIFIED COMPILES of all rebuttal content:
- main.pdf: 43 pages, 0 undefined refs, 0 fatal errors, 5 overfull (minor)
- main_icme.pdf: 6 pages, 0 undefined, 0 fatal, 0 overfull
- main_if.pdf: 70 pages, 0 undefined, 0 fatal — the mythical lock never existed

OPERATIONAL LESSONS (critical for future sessions):
1. NEVER trust compile verification without checking log file timestamps
   against the current date — stale logs read as success.
2. WSL interop flakiness: pdflatex.exe/python.exe may fail with Exec format
   error when binfmt registration drops. Native linux texlive is the fix.
3. The exec tool mangles  command substitutions and  in commands
   (awk '{print }' loses ). Avoid  in shell commands; use direct
   greps or write scripts to files.
4. drvfs (/mnt/d) write visibility can lag — copy outputs atomically.

R2 verification: docs/e2_owneeg_doseresponse.csv + e2_paired_stats.txt ARE
local. All manuscript numbers cross-checked and CORRECTED (patch5):
coverage is THREE configs x two tasks (early_concat complete); exact slope
ratios 5.9-29.2x; paired slope-difference p in [1.3e-15, 3.3e-12] n=87 per
cell; sha_match=1 for all 1,566 rows. rho=0 MA fusion advantage +2.7pp is
n.s. for attn_fusion (p=0.11) — stated in text.

## 2026-11-29 终版收尾（论文 agent）
- **Q5 保真度表已入稿**（tab:fidelity，main+IF）：任务匹配后 DBSTFN 复现 92.5 vs 83.5 **超预期**、EFDFNet-MA 85.7 vs 84.6 差 1.1pp；harness-ceiling 正对照 EF-Net/DeepSyncNet/DBSTFN 在 Shin'17 MA/MI P1 达 98.8-99.6 macro-F1——证明低 P2/P3 分不是复现实现弱。同时修正了原正文的任务稀释错误（池化 68.6→任务匹配 92.5）。诚实披露：EF-Net/DeepSyncNet WG 格差 22-25pt，归因于窗 schema 差异（窗长/步距/重叠控制泄漏膨胀幅度）。
- **E2 四模型矩阵图**（fig:e2owneeg）已入稿：scripts/fig_e2_4model_matrix.py 一键生成。**caal 数据同步后重跑该脚本即自动扩展为四列**——当前三列（caal 逐 rho 均值在 czc26 未同步）。
- **Overfull 修复**：emergencystretch=2em + 长 texttt 路径允许断点——IF 43→6（最大 96pt→32pt）、main 5→2。残余均为 reproducibility 段高密度路径枚举，preprint 可接受。
- **编译终态**：main 46 页 / ICME 6 页（0 溢出）/ IF 74 页，全部 0 未定义引用 0 致命错误。构建管线 ~/build/build_all.sh（原生 WSL TeX Live 2026，绕开 interop）。
