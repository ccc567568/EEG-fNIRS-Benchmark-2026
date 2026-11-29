# Rebuttal patch 4: integrate R2 own-EEG-arm dose-response (reviewer M1c causal evidence)
# Numbers as reported by the experiment agent 2026-11-27/28: 1,566 case pairs with
# per-case split_sha1 equality (fixed test set), n=87 per cell (29 subjects x 3 seeds).
import io

P = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = io.open(P, encoding='utf-8').read()
edits = []

# ---- R2-1: extend the E2 paragraph with the own-EEG-arm dose-response ----
old = ("those rows contribute level means but not contamination estimates.")
new = ("those rows contribute level means but not contamination estimates.\n"
       "\\paragraph{Own-EEG-arm dose--response.}\n"
       "The missing causal control---the same injection applied to the identical-architecture "
       "EEG arm on \\emph{the same test instances}---now exists for two configurations on two "
       "tasks. Across 1{,}566 multimodal/own-EEG case pairs with per-case split-hash equality "
       "(29 participants $\\times$ 3 seeds per cell), the fusion arm's score responds to the "
       "injected dependency 6--28 times faster than its own EEG arm's. On MA, raising nominal "
       "$\\rho$ from 0 to 0.7 lifts AttnFusion's multimodal score from 0.733 to 0.954 "
       "($+22.2$pp) against $+2.0$pp for its EEG arm (0.706$\\to$0.726; sensitivity ratio "
       "11$\\times$); CrossAttn-v2 moves $+20.4$pp against $+3.4$pp (6$\\times$). On MI the "
       "asymmetry widens: AttnFusion $+24.8$pp against $+1.5$pp (16$\\times$), CrossAttn-v2 "
       "$+25.2$pp against $+0.9$pp (28$\\times$). Two implications follow. First, the excess "
       "inflation of fusion evaluations is not a passive property of the data---the EEG arm of "
       "the same architecture, exposed to the same corrupted training pool, barely responds; "
       "the cross-modal pathway is the conduit through which window-mixing reaches the fusion "
       "score. Second, the clean baseline is honest about the benefit: at $\\rho{=}0$ the "
       "fusion advantage on MA is 2.7pp (0.733 vs 0.706), far below what the injected "
       "condition produces---the large fusion gains that window-mixed evaluations report are, "
       "in substantial part, artefacts of the dependency they inject. Coverage remains two "
       "recipes on two tasks plus partial earlier cohorts, so we report the ratio as a "
       "mechanism demonstration rather than a universal constant; the realized-contamination "
       "rescaling above applies to both arms symmetrically.")
edits.append(('R2-1', old, new))

# ---- R2-2: strengthen the M1 qualification ----
old = ("the dose-response experiments that isolate training-side dependency at a fixed test "
       "set cover only a small number of configurations, and we therefore read the "
       "decomposition as directional rather than exact.")
new = ("the dose--response experiments that isolate training-side dependency at a fixed test "
       "set cover a small number of configurations---but where they exist, they confirm the "
       "direction causally: the fusion arm's score responds to injected dependency 6--28 "
       "times faster than its own EEG arm's on identical test instances, so the excess "
       "inflation is a property of the fusion evaluation pipeline rather than of the data "
       "alone for the tested configurations.")
edits.append(('R2-2', old, new))

# ---- R2-3: abstract — one clause on causal evidence in first finding ----
old = ("stays at $+5.5$pp when the four clock-solvable ds007554 subtasks are excluded, and is not "
       "explained away by P1 performance level, task, or dataset covariates.")
new = ("stays at $+5.5$pp when the four clock-solvable ds007554 subtasks are excluded, is not "
       "explained away by P1 performance level, task, or dataset covariates, and has a "
       "dose-responsive causal mechanism: under fixed-test dependency injection the fusion "
       "arm's score inflates 6--28 times faster than its own EEG arm's on identical test "
       "instances.")
edits.append(('R2-3', old, new))

# ---- R2-4: conclusions RQ2 — extend E2 sentence ----
old = ("The E2 dose--response, re-anchored by hash-verified split artifacts, runs on realized "
       "contamination at roughly one-half to two-thirds of the nominal dial;")
new = ("The E2 dose--response, re-anchored by hash-verified split artifacts, runs on realized "
       "contamination at roughly one-half to two-thirds of the nominal dial, and its "
       "own-EEG-arm control establishes the causal asymmetry: fusion arms inflate 6--28 "
       "times faster than the identical architecture's EEG arm on identical test instances;")
edits.append(('R2-4', old, new))

applied, failed = [], []
for tag, old, new in edits:
    c = src.count(old)
    if c == 1:
        src = src.replace(old, new)
        applied.append(tag)
    else:
        failed.append((tag, c))
io.open(P, 'w', encoding='utf-8').write(src)
print('applied:', applied, '| failed:', failed)
print('control chars:', sum(1 for ch in src if ord(ch) < 32 and ch != '\n'))
