# Rebuttal patch 3: M4 validation-isolation disclosure, driven by R1 audit
# (docs/P2_VALIDATION_AUDIT.md — 5,033 frozen splits empirically cross-referenced)
import io

P = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = io.open(P, encoding='utf-8').read()
edits = []

# ---- V1: methods protocols paragraph — validation construction disclosure ----
old = ("Model selection uses fixed per-job configs with early stopping on the validation "
       "partition; no test-side information enters hyperparameter choice.")
new = ("Model selection uses fixed per-job configs with early stopping on the validation "
       "partition; no test-side information enters hyperparameter choice. The validation "
       "construction is itself a protocol property and we state it explicitly: in every P2 "
       "family validation windows are drawn from the \\emph{same sessions as training}---"
       "trial-grouped for the frozen-split families (MA/MI/WG/NBACK/DSR), block- or "
       "pseudo-chunk-grouped for ds007554 and HEFMI---so validation is group-disjoint from "
       "training but \\emph{not} session-isolated, and on dense-window families validation "
       "windows can be temporally adjacent to training windows (on HEFMI\\_P every audited "
       "validation window has a training-window onset within 3~s in the same session). "
       "Early stopping on this validation therefore uses an optimistic proxy for "
       "session-generalisation. An empirical cross-reference of all 5{,}033 frozen P2 split "
       "artifacts against per-window metadata confirms that the held-out \\emph{test} session "
       "remains strictly isolated---zero train/validation leakage into test in every audited "
       "split (\\texttt{docs/p2\\_validation\\_audit.csv})---so all reported P2 numbers depend "
       "only on the isolated test session, while the validation overlap qualifies the "
       "model-selection stage as a protocol limitation we carry through the text.")
edits.append(('V1', old, new))

# ---- V2: abstract — precision on 'honest evaluation' (two spots) ----
old = ("This benchmark asks when fusion provides additional predictive value, and whether the "
       "answer survives honest evaluation.")
new = ("This benchmark asks when fusion provides additional predictive value, and whether the "
       "answer survives session-held-out test evaluation.")
edits.append(('V2', old, new))

old = ("fusion helps on specific task structures, under honest evaluation, and the strongest "
       "precondition is measurable in advance:")
new = ("fusion helps on specific task structures, under session-held-out test evaluation, and "
       "the strongest precondition is measurable in advance:")
edits.append(('V3', old, new))

# ---- V3: strengthen line-296 audit sentence with the new empirical numbers ----
old = ("consistent with P2's clean test partition coexisting with a leaky model-selection "
       "signal.")
new = ("consistent with P2's clean test partition coexisting with a leaky model-selection "
       "signal. The split-artifact audit extends this to all P2 families: across the 5{,}033 "
       "frozen P2 splits the held-out test session is empirically leakage-free in every split, "
       "while validation windows share sessions with training everywhere by construction "
       "(100\\% of validation windows on HEFMI\\_P carry a training-window onset within 3~s), "
       "so model selection---not test evaluation---is the stage exposed to within-session "
       "autocorrelation.")
edits.append(('V4', old, new))

# ---- V4: limitations paragraph — validation as explicit boundary ----
old = ("Third, the field-level statements describe the surveyed corpus and this registry;")
new = ("Third, validation in P2 is group-disjoint but not session-isolated, so early stopping "
       "is calibrated on a proxy that is optimistic for session generalisation; the reported "
       "numbers are test-side and unaffected, but a session-isolated or no-validation "
       "retraining sensitivity is the correct future control rather than a claim we make now. "
       "Fourth, the field-level statements describe the surveyed corpus and this registry;")
edits.append(('V5', old, new))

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
print('remaining bare-honest count:', src.count('honest evaluation'))
