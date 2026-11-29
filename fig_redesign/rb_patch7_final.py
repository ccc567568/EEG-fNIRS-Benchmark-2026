# Rebuttal patch 7: integrate R4-HEFMI null, seed-coverage limitation, conclusion updates.
# Applies to main.tex and main_if.tex in parallel (per handoff discipline).
import io

FILES = ['/mnt/d/EEG-fNIRS/manuscript/main.tex', '/mnt/d/EEG-fNIRS/manuscript/main_if.tex']

# ---- E1: HEFMI_P permutation null, appended to the MA null paragraph ----
ma_null_anchor = ("shows no label-dependent signal at all---one fold where the task itself "
                  "carries nothing to learn.")
hefmi_add = (" The complementary extension probes the strongest positive-gain stratum "
             "(AttnFusion $\\times$ HEFMI\\_P $\\times$ P3, 19 participants, five permutations "
             "per participant): the true-label mean macro-F1 of 0.509 sits barely above the "
             "permutation null mean of 0.491, and only 4 of 19 participants (S01, S13, S16, "
             "S20) reach the empirical 95\\% null quantile---for the remaining fifteen the "
             "measured fusion gain is indistinguishable from label shuffling. The resolution "
             "is coarse at five permutations per participant, so we read this as a strong "
             "caution rather than a refutation: even the benchmark's most favourable cell "
             "owes much of its apparent gain to structure the null can reproduce.")

# ---- E2: seed-coverage limitation for the Limitations section ----
# inserted before the closing of the limitations section; anchor on a stable phrase.
seed_anchor = "\\section{Limitations and Reproducibility}"
seed_para = (seed_anchor +
             "\n\\paragraph{Seed and budget coverage.} The inflation reference strata "
             "(P1 window-mixed controls) are single-seed throughout by construction of the "
             "historical reproduction queues; they serve as protocol-inflation illustrations, "
             "not inferential claims, and no headline count in this paper rests on them alone. "
             "The main session-held-out and leave-one-subject-out strata carry three seeds "
             "in most cells (73 of 245 main-evaluation cells, mostly the most expensive "
             "P3 jobs, remain single-seed), while the dose--response family that carries "
             "the causal claims is three-seed complete in every cell. Budget fairness of "
             "the own-EEG contrast is constructive rather than assumed: a census of all "
             "22{,}307 generated configurations finds the two arms differing in exactly one "
             "field (\\texttt{docs/r5\\_budget\\_seed\\_report.md}).\n")

# ---- E3: conclusion dual-reference count update ----
concl_old = ("Against the two independent references the requirement is stricter still: "
             "on the same valid folds, only 1 of 40 dual-reference strata supports fusion "
             "beating \\emph{both} the EEGNet and fNIRS-CNN arms---the cells that beat the "
             "fNIRS reference largely lose to EEGNet and vice versa.")
concl_new = ("Against the two independent references the requirement is stricter still: "
             "re-pairing the frozen ledger across code versions wherever per-case split "
             "hashes certify identical test instances expands the matrix to all nineteen "
             "fusion candidates---including the fifteen published architectures---across "
             "379 strata, and under the participant-pooled bootstrap-sign rule \\textbf{no "
             "stratum is significantly positive against both references on the same folds}; "
             "the single original dual win does not survive the fuller pairing, and the "
             "cells that beat the fNIRS reference largely lose to EEGNet and vice versa.")

# ---- E4: conclusion RQ2 caal addendum ----
rq2_old = ("fusion arms inflate sixfold-to-thirtyfold faster than the identical architecture's "
           "EEG arm on identical test instances (three recipes $\\times$ two tasks, paired "
           "$p < 10^{-11}$ per cell);")
rq2_new = ("fusion arms inflate sixfold-to-thirtyfold faster than the identical architecture's "
           "EEG arm on identical test instances (three window-level recipes $\\times$ two "
           "tasks, paired $p < 10^{-11}$ per cell), while the channels-input CAAL-v2 "
           "architecture is essentially immune to the bit-identical injection---the "
           "dose--response curve therefore diagnoses which fusion structures conduct "
           "leakage rather than indicting fusion as such;")

# ---- E5: conclusion RQ3 onset-jitter addendum ----
rq3_old = ("on the four DS7 activity/rest sub-tasks a single stimulus-onset threshold "
           "already separates every held-out subject perfectly, so high scores there "
           "certify nothing about decoding.")
rq3_new = ("on the four DS7 activity/rest sub-tasks a single stimulus-onset threshold "
           "already separates every held-out subject perfectly---a structural property "
           "of the experiment design that survives $\\pm2$s onset jitter without loss, "
           "not a windowing artefact---so high scores there certify nothing about decoding.")

edits = [
    ('E1-hefmi-null', ma_null_anchor, ma_null_anchor + hefmi_add),
    ('E2-seed-limit', seed_anchor, seed_para),
    ('E3-concl-dualref', concl_old, concl_new),
    ('E4-concl-caal', rq2_old, rq2_new),
    ('E5-concl-jitter', rq3_old, rq3_new),
]

for path in FILES:
    src = io.open(path, encoding='utf-8').read()
    name = path.split('/')[-1]
    for tag, old, new in edits:
        c = src.count(old)
        if c == 1:
            src = src.replace(old, new)
            print('%s %s: applied' % (name, tag))
        elif c == 0:
            print('%s %s: ANCHOR NOT FOUND' % (name, tag))
        else:
            print('%s %s: ambiguous (%d copies) - skipped' % (name, tag, c))
    io.open(path, 'w', encoding='utf-8').write(src)
    ctrl = sum(1 for ch in src if ord(ch) < 32 and ch != '\n')
    print('%s ctrl chars: %d' % (name, ctrl))
