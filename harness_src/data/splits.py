"""Trial / session / LOSO split utilities."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

Protocol = Literal["P1_trial", "P2_session", "P3_loso", "window_random_leakage"]

# Frozen split files written by the make_* generators carry descriptive
# protocol names that differ from the cfg protocol string. Map every known
# alias to the canonical cfg-side name so cross-pipeline consumers can
# verify identity instead of rejecting equivalent names.
PROTOCOL_ALIASES = {
    "P2_v2": "P2_session",
    "P2_session_aware": "P2_session",
    "P2_session": "P2_session",
    "P1_row_random": "window_random_leakage",
    "P1_row_random_aware": "window_random_leakage",
    "window_random_leakage": "window_random_leakage",
    "P1_trial_aware": "P1_trial",
    "P1_trial": "P1_trial",
    "P3_loso": "P3_loso",
    "E2_dep": "E2_dep",
    # M5 sensitivity reruns consume P2_session frozen splits verbatim;
    # the distinct labels exist only so ledger rows can never collide
    # with the frozen P2 universe.
    "P2fixedepoch": "P2_session",
    "P2sessiso": "P2_session",
}


def canonical_protocol(p: object) -> str:
    return PROTOCOL_ALIASES.get(str(p), str(p))


def trial_codes(sess_arr: np.ndarray, blk_arr) -> np.ndarray:
    """Per-subject trial ids: (session, block) pairs; degenerate metadata
    (fewer than 2 trials per session) falls back to 5-window pseudo-trials."""
    sess_arr = np.asarray(sess_arr)
    if blk_arr is not None:
        k = np.stack([sess_arr, np.asarray(blk_arr)], axis=1)
        codes = np.unique(k, axis=0, return_inverse=True)[1]
        if np.unique(codes).size >= 2 * np.unique(sess_arr).size:
            return codes.astype(np.int64)
    return (np.arange(len(sess_arr)) // 5).astype(np.int64)


def flat_group_ids(sess_list, block_list) -> np.ndarray:
    """Composite (subject, trial) group id per dataset row."""
    return np.concatenate([
        si * 1_000_000 + trial_codes(s, block_list[si]
                                     if block_list is not None else None)
        for si, s in enumerate(sess_list)
    ])


def trial_grouped_val(
    train_idx: np.ndarray,
    group_of: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Val split by whole groups (real trial ids). Never splits a trial
    across train/val. group_of[flat] = integer group id per dataset row."""
    if val_ratio <= 0 or train_idx.size == 0:
        return train_idx, np.zeros(0, dtype=train_idx.dtype)
    groups: dict[int, list[int]] = {}
    for i in train_idx.tolist():
        groups.setdefault(int(group_of[i]), []).append(i)
    keys = np.asarray(sorted(groups))
    rng = np.random.default_rng(seed)
    order = rng.permutation(keys.size)
    n_val = int(round(keys.size * val_ratio))
    n_val = min(max(n_val, 1), keys.size - 1) if keys.size > 1 else 0
    val_keys = set(keys[order[:n_val]].tolist())
    tr, va = [], []
    for k in keys.tolist():
        (va if k in val_keys else tr).extend(groups[k])
    return np.asarray(tr, train_idx.dtype), np.asarray(va, train_idx.dtype)


@dataclass
class SplitConfig:
    protocol: Protocol
    n_trials_per_subject: int = 60
    n_windows_per_trial: int = 10
    n_sessions: int = 3
    windows_per_session: int = 200
    held_out_subject: str | None = None
    held_out_session: int | None = None
    seed: int = 42
    val_ratio: float = 0.15
    """Fraction of *train* indices held out for early-stopping validation."""


def _subject_window_ranges(n_subjects: int, cfg: SplitConfig) -> list[tuple[int, int]]:
    per_subj = cfg.n_trials_per_subject * cfg.n_windows_per_trial
    return [(i * per_subj, (i + 1) * per_subj) for i in range(n_subjects)]


def _trial_holdout_mask(n_subjects: int, cfg: SplitConfig, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask over all subjects' windows; True = test trial window."""
    per_subj = cfg.n_trials_per_subject * cfg.n_windows_per_trial
    n_hold = max(1, cfg.n_trials_per_subject // 5)
    masks = []
    for _ in range(n_subjects):
        trial_ids = np.repeat(np.arange(cfg.n_trials_per_subject), cfg.n_windows_per_trial)
        hold = rng.choice(cfg.n_trials_per_subject, size=n_hold, replace=False)
        masks.append(np.isin(trial_ids, hold))
    return np.concatenate(masks) if masks else np.zeros(0, dtype=bool)


def make_split_indices(
    n_subjects: int,
    cfg: SplitConfig,
    subject_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_indices, test_indices) over flattened window index space."""
    per_subj = cfg.n_trials_per_subject * cfg.n_windows_per_trial
    total = n_subjects * per_subj
    all_idx = np.arange(total)

    if cfg.protocol == "P1_trial":
        # Trial-level holdout *per subject* so multi-subject runs stay aligned.
        rng = np.random.default_rng(cfg.seed)
        mask = _trial_holdout_mask(n_subjects, cfg, rng)
        if mask.shape[0] != total:
            raise ValueError(f"P1_trial mask length {mask.shape[0]} != total windows {total}")
        test = all_idx[mask]
        train = all_idx[~mask]
        return train, test

    if cfg.protocol == "P2_session":
        # Official STA-Net: leave-one-session-out, 3 x 200 windows per subject.
        if cfg.held_out_session is None:
            cfg.held_out_session = 0
        if not (0 <= cfg.held_out_session < cfg.n_sessions):
            raise ValueError(f"held_out_session {cfg.held_out_session} out of range")
        if per_subj != cfg.n_sessions * cfg.windows_per_session:
            raise ValueError(
                f"Subject windows {per_subj} != n_sessions*windows_per_session "
                f"({cfg.n_sessions}*{cfg.windows_per_session})"
            )
        test_blocks = []
        for s in range(n_subjects):
            base = s * per_subj + cfg.held_out_session * cfg.windows_per_session
            test_blocks.append(np.arange(base, base + cfg.windows_per_session))
        test = np.concatenate(test_blocks)
        train = np.setdiff1d(all_idx, test)
        return train, test

    if cfg.protocol == "P3_loso":
        if subject_names is None or cfg.held_out_subject is None:
            raise ValueError("P3_loso requires subject_names and held_out_subject")
        si = subject_names.index(cfg.held_out_subject)
        start, end = si * per_subj, (si + 1) * per_subj
        test = np.arange(start, end)
        train = np.setdiff1d(all_idx, test)
        return train, test

    if cfg.protocol == "window_random_leakage":
        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(total)
        split = int(0.8 * total)
        return perm[:split], perm[split:]

    raise ValueError(f"Unknown protocol {cfg.protocol}")


def split_train_val(
    train_idx: np.ndarray,
    val_ratio: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Held-out validation from train indices (window-random; leakage-prone).

    Prefer ``split_train_val_trial_grouped`` for P2_v2.
    """
    if val_ratio <= 0 or train_idx.size == 0:
        return train_idx, np.zeros(0, dtype=train_idx.dtype)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_idx.size)
    n_val = max(1, int(round(train_idx.size * val_ratio)))
    n_val = min(n_val, max(1, train_idx.size // 4))
    val_pos = perm[:n_val]
    train_pos = perm[n_val:]
    return train_idx[train_pos], train_idx[val_pos]


def _trial_key(flat_idx: int, windows_per_subject: int, windows_per_trial: int) -> tuple[int, int]:
    sid = int(flat_idx) // windows_per_subject
    local = int(flat_idx) % windows_per_subject
    return sid, local // windows_per_trial


def split_train_val_trial_grouped(
    train_idx: np.ndarray,
    val_ratio: float,
    seed: int = 42,
    *,
    n_subjects: int,
    windows_per_subject: int,
    windows_per_trial: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Split train-pool windows by whole trials (never split a trial's 10 windows).

    Per-subject: shuffle that subject's trials, hold out ``val_ratio`` of them.
    """
    if val_ratio <= 0 or train_idx.size == 0:
        return train_idx, np.zeros(0, dtype=train_idx.dtype)
    groups: dict[tuple[int, int], list[int]] = {}
    for i in train_idx.tolist():
        key = _trial_key(int(i), windows_per_subject, windows_per_trial)
        groups.setdefault(key, []).append(int(i))
        if len(groups[key]) > windows_per_trial:
            raise ValueError(f"trial {key} has {len(groups[key])} windows; expected <= {windows_per_trial}")
    rng = np.random.default_rng(seed)
    train_out: list[int] = []
    val_out: list[int] = []
    for sid in range(n_subjects):
        trials = sorted(tid for (s, tid) in groups if s == sid)
        if not trials:
            continue
        order = rng.permutation(len(trials))
        n_val = int(round(len(trials) * val_ratio))
        n_val = min(max(n_val, 1), len(trials) - 1) if len(trials) > 1 else 0
        val_trials = {trials[int(j)] for j in order[:n_val]}
        for tid in trials:
            bucket = val_out if tid in val_trials else train_out
            bucket.extend(groups[(sid, tid)])
    return np.asarray(train_out, dtype=train_idx.dtype), np.asarray(val_out, dtype=train_idx.dtype)


def assert_trial_grouped(
    idx: np.ndarray,
    *,
    windows_per_subject: int,
    windows_per_trial: int = 10,
) -> None:
    """Fail if any trial is only partially present."""
    groups: dict[tuple[int, int], int] = {}
    for i in idx.tolist():
        key = _trial_key(int(i), windows_per_subject, windows_per_trial)
        groups[key] = groups.get(key, 0) + 1
    bad = {k: n for k, n in groups.items() if n != windows_per_trial}
    if bad:
        raise AssertionError(f"partial trials in split: {list(bad.items())[:8]}")


def make_p2_split_sessionaware(
    session_ids: list[np.ndarray],
    subject_names: list[str],
    held_out_session: int,
    seed: int = 42,
    val_ratio: float = 0.15,
    groups: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Leave-one-session-out driven by per-row session ids (variable structure).

    ``session_ids[s]`` is the session label for every window of subject s.
    ``groups`` optionally supplies per-window group ids (e.g. stimulus blocks);
    the validation split then never splits a group across train/val.
    """
    test_idx: list[int] = []
    train_pool: list[int] = []
    bounds: list[tuple[int, int]] = []
    pos = 0
    for sess in session_ids:
        n = len(sess)
        bounds.append((pos, pos + n))
        test_idx.extend((pos + np.nonzero(sess == held_out_session)[0]).tolist())
        train_pool.extend((pos + np.nonzero(sess != held_out_session)[0]).tolist())
        pos += n

    # group-aware val split: hold whole groups out of the training pool.
    # Degenerate groups (e.g. a single block id, as in ds007554) fall back to
    # 10-window pseudo-groups so val_ratio stays meaningful.
    train_set = set(train_pool)
    gmap: dict[tuple[int, int], list[int]] = {}
    for s, (lo, hi) in enumerate(bounds):
        g = groups[s] if groups is not None else None
        if g is None or np.unique(g).size < 2:
            g = np.arange(hi - lo) // 10
        for row, flat in enumerate(range(lo, hi)):
            if flat in train_set:
                gmap.setdefault((s, int(g[row])), []).append(flat)
    keys = sorted(gmap)
    rng = np.random.default_rng(seed)
    n_val_groups = max(1, int(round(len(keys) * val_ratio)))
    n_val_groups = min(n_val_groups, max(1, len(keys) - 1))
    val_keys = set(rng.permutation(len(keys))[:n_val_groups].tolist())
    val_idx = [i for k_i, k in enumerate(keys) if k_i in val_keys for i in gmap[k]]
    train_idx = sorted(set(train_pool) - set(val_idx))

    return {
        "protocol": "P2_session_aware",
        "held_out_session": int(held_out_session),
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "subjects": list(subject_names),
        "n_subjects": len(subject_names),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "train_idx": sorted(train_idx),
        "val_idx": sorted(val_idx),
        "test_idx": sorted(test_idx),
    }


def make_p1_split_rowrandom(
    session_ids: list[np.ndarray],
    subject_names: list[str],
    seed: int = 42,
    test_ratio: float = 0.2,
) -> dict[str, Any]:
    """Window-level random holdout per subject (the leaky 'paper' protocol P1)."""
    rng = np.random.default_rng(seed)
    test_idx: list[int] = []
    train_idx: list[int] = []
    pos = 0
    for sess in session_ids:
        n = len(sess)
        perm = rng.permutation(n)
        n_test = int(round(n * test_ratio))
        test_idx.extend((pos + perm[:n_test]).tolist())
        train_idx.extend((pos + perm[n_test:]).tolist())
        pos += n
    return {
        "protocol": "P1_row_random",
        "seed": int(seed),
        "subjects": list(subject_names),
        "n_train": len(train_idx),
        "n_val": 0,
        "n_test": len(test_idx),
        "train_idx": sorted(train_idx),
        "val_idx": [],
        "test_idx": sorted(test_idx),
    }


def make_p1_trial_holdout(
    session_ids: list[np.ndarray],
    subject_names: list[str],
    seed: int = 42,
    groups: list[np.ndarray] | None = None,
    test_ratio: float = 0.2,
) -> dict[str, Any]:
    """Trial/block-level holdout per subject for session-aware datasets.

    Groups are (session_id, block_id) pairs; a whole group goes to either train
    or test — no window of a held-out block leaks into training. This is the
    intermediate protocol between row-random (P1) and session-held-out (P2):
    it removes within-trial adjacency leakage while keeping sessions pooled.
    Degenerate group ids (e.g. a single block id) fall back to 10-window
    pseudo-trials; a subject with fewer than 2 usable groups falls back to
    row-random for that subject only.
    """
    rng = np.random.default_rng(seed)
    test_idx: list[int] = []
    train_idx: list[int] = []
    pos = 0
    for s, sess in enumerate(session_ids):
        n = len(sess)
        g = groups[s] if groups is not None else None
        if g is None or np.unique(g).size < 2:
            g = np.arange(n) // 10
        gkey = np.stack([np.asarray(sess), np.asarray(g)], axis=1)
        uniq = np.unique(gkey, axis=0)
        if uniq.shape[0] < 2:
            perm = rng.permutation(n)
            n_test = int(round(n * test_ratio))
            test_idx.extend((pos + perm[:n_test]).tolist())
            train_idx.extend((pos + perm[n_test:]).tolist())
        else:
            n_test_g = int(round(uniq.shape[0] * test_ratio))
            n_test_g = min(max(1, n_test_g), uniq.shape[0] - 1)
            test_groups = set(rng.permutation(uniq.shape[0])[:n_test_g].tolist())
            gidx = np.empty(n, dtype=np.int64)
            lookup = {tuple(u): i for i, u in enumerate(uniq)}
            for i in range(n):
                gidx[i] = lookup[tuple(gkey[i])]
            test_mask = np.isin(gidx, list(test_groups))
            test_idx.extend((pos + np.nonzero(test_mask)[0]).tolist())
            train_idx.extend((pos + np.nonzero(~test_mask)[0]).tolist())
        pos += n
    return {
        "protocol": "P1_trial_aware",
        "seed": int(seed),
        "subjects": list(subject_names),
        "n_train": len(train_idx),
        "n_val": 0,
        "n_test": len(test_idx),
        "train_idx": sorted(train_idx),
        "val_idx": [],
        "test_idx": sorted(test_idx),
    }


def make_e2_dep_split(
    trial_keys: list[np.ndarray],
    subject_names: list[str],
    seed: int = 42,
    leak_ratio: float = 0.0,
    hold_frac: float = 0.45,
    val_ratio: float = 0.15,
    y_list: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Controlled same-trial-dependency split (experiment E2, design v2).

    Order of operations (all sets fixed BEFORE the ratio arm is applied):

    1. Per subject, class-stratified holdout of ``hold_frac`` trials; each
       held trial's windows split half/half into the *fixed* test set and
       the contamination pool.
    2. Non-held trials split by whole trial into a *fixed* clean validation
       set (``val_ratio`` of clean trials per class) and the clean-train pool.
    3. Contamination: per class, the pool is given one rng order; arm rho
       takes the prefix ``round(rho*|pool_c|)`` -- nested across arms
       (rho=0.3's contam set is a subset of rho=0.7's). The same number of
       clean-train windows of class c are dropped (also prefix of a fixed
       order), so |train| and per-class train counts are identical for
       every rho.

    ``leak_ratio`` = fraction OF THE POOL injected; ``leak_ratio_realized``
    = contam / |train|. Subjects with fewer than 4 trials fall back to a
    window-random 80/20 and are named in ``degenerate_subjects`` — callers
    must not silently describe those rows as same-trial.

    Returns realized index lists + a content hash for provenance (E0).
    """
    if not 0.0 <= leak_ratio <= 1.0:
        raise ValueError("leak_ratio must be in [0,1]")
    rng = np.random.default_rng(seed)
    test_idx: list[int] = []
    val_idx: list[int] = []
    clean_idx: list[int] = []          # clean windows remaining in train
    contam_idx: list[int] = []
    contam_pool_total = 0
    degenerate_subjects: list[str] = []
    quota_unsatisfied: dict[int, int] = {}
    n_mixed_label_blocks = 0
    pos = 0
    for s_i, codes in enumerate(trial_keys):
        codes = np.asarray(codes)
        n = len(codes)
        uniq = np.unique(codes)
        if uniq.size < 4:
            degenerate_subjects.append(subject_names[s_i])
            perm = rng.permutation(n)
            cut = int(round(n * 0.8))
            clean_idx.extend((pos + perm[:cut]).tolist())
            test_idx.extend((pos + perm[cut:]).tolist())
            pos += n
            continue

        y_s = np.asarray(y_list[s_i]) if y_list is not None else None
        # block -> majority class (blocks like DSR can be mixed-label;
        # quota pairing below uses TRUE window labels, not block class)
        t_class = {}
        t_mixed = {}
        for t in uniq.tolist():
            w = np.nonzero(codes == t)[0]
            if y_s is not None:
                labs, cnt = np.unique(y_s[w].astype(int), return_counts=True)
                t_class[t] = int(labs[cnt.argmax()])
                t_mixed[t] = labs.size > 1
                n_mixed_label_blocks += int(labs.size > 1)
            else:
                t_class[t] = 0
                t_mixed[t] = False

        # 1) holdout at BLOCK level, stratified by block majority class
        hold_trials: set[int] = set()
        for c in sorted(set(t_class.values())):
            cand = np.array([t for t in uniq if t_class[t] == c])
            rng.shuffle(cand)
            n_hold = max(1, int(round(hold_frac * cand.size))) \
                if cand.size >= 2 else 0
            hold_trials.update(cand[:n_hold].tolist())
        if len(hold_trials) >= uniq.size:
            hold_trials = set(sorted(hold_trials)[: max(1, uniq.size - 1)])

        pool_windows: list[int] = []
        clean_trials_w: list[np.ndarray] = []
        for t in uniq.tolist():
            w = np.nonzero(codes == t)[0]
            w = w[rng.permutation(w.size)]
            if t in hold_trials:
                half = w.size // 2
                test_idx.extend((pos + w[:half]).tolist())
                pool_windows.extend((pos + w[half:]).tolist())
            else:
                clean_trials_w.append(pos + w)
        contam_pool_total += len(pool_windows)

        # 2) fixed trial-level val split over clean trials, stratified by
        #    block majority class (mixed blocks stay whole — never split)
        clean_train_w: list[int] = []
        grp: dict[int, list[int]] = {}
        for k, w in enumerate(clean_trials_w):
            tc = int(np.bincount(y_s[w - pos].astype(int)).argmax()) \
                if y_s is not None else 0
            grp.setdefault(tc, []).append(k)
        for c, ks in grp.items():
            order = rng.permutation(len(ks))
            n_v = int(round(len(ks) * val_ratio))
            n_v = min(max(n_v, 1), len(ks) - 1) if len(ks) > 1 else 0
            val_pick = set(order[:n_v].tolist())
            for j, k in enumerate(ks):
                (val_idx if j in val_pick else
                 clean_train_w).extend(clean_trials_w[k].tolist())

        # 3) contamination paired by TRUE window label (mixed-label safe):
        #    pool windows and clean-train windows are each keyed by their
        #    real label; inject n_c of label c and drop n_c clean of label c
        #    => |train| and per-LABEL train counts identical for every rho.
        clean_train_w = np.asarray(clean_train_w, dtype=np.int64)
        pool_windows = np.asarray(pool_windows, dtype=np.int64)
        if y_s is not None:
            lab_of = {int(i): int(y_s[int(i) - pos]) for i in
                      np.concatenate([clean_train_w, pool_windows]).tolist()}
        else:
            lab_of = {int(i): 0 for i in
                      np.concatenate([clean_train_w, pool_windows]).tolist()}
        labels_all = sorted(set(lab_of.values()))
        clean_keep: list[int] = []
        for c in labels_all:
            pool_c = np.asarray([i for i in pool_windows.tolist()
                                 if lab_of[int(i)] == c], dtype=np.int64)
            clean_c = np.asarray([i for i in clean_train_w.tolist()
                                  if lab_of[int(i)] == c], dtype=np.int64)
            pool_c = pool_c[rng.permutation(pool_c.size)]
            clean_c = clean_c[rng.permutation(clean_c.size)]
            n_c = min(int(round(leak_ratio * pool_c.size)), clean_c.size)
            deficit = int(round(leak_ratio * pool_c.size)) - n_c
            if deficit > 0:
                quota_unsatisfied[c] = quota_unsatisfied.get(c, 0) + deficit
            contam_idx.extend(pool_c[:n_c].tolist())
            clean_keep.extend(clean_c[n_c:].tolist())
        clean_idx.extend(clean_keep)
        pos += n

    n_train = len(clean_idx) + len(contam_idx)
    realized = len(contam_idx) / max(1, n_train)
    train_sorted = sorted(clean_idx) + sorted(contam_idx)
    # fail-fast invariants (audit SYS-24): hard assert, not just printed
    _tr, _va, _te = set(train_sorted), set(val_idx), set(test_idx)
    assert not (_tr & _va), "E2 split: train/val overlap"
    assert not (_tr & _te), "E2 split: train/test overlap"
    assert not (_va & _te), "E2 split: val/test overlap"
    assert n_train > 0 and len(_te) > 0, "E2 split: empty train or test"
    idx_bytes = (
        np.asarray(train_sorted, np.int64).tobytes()
        + np.asarray(sorted(val_idx), np.int64).tobytes()
        + np.asarray(sorted(test_idx), np.int64).tobytes()
    )
    return {
        "protocol": "E2_dep",
        "e2_design": "v2",
        "seed": int(seed),
        "subjects": list(subject_names),
        "leak_ratio": float(leak_ratio),          # fraction of pool injected
        "leak_ratio_realized": float(realized),   # fraction of final train
        "contam_pool_windows": int(contam_pool_total),
        "degenerate_subjects": degenerate_subjects,
        "mixed_label_blocks": int(n_mixed_label_blocks),
        "quota_unsatisfied": {str(k): int(v) for k, v in quota_unsatisfied.items()},
        "label_quota_pairing": "window_label",  # contam/clean paired by true window label
        "n_train": n_train,
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "split_sha1": hashlib.sha1(idx_bytes).hexdigest()[:12],
        "train_idx": train_sorted,
        "train_clean_idx": sorted(clean_idx),
        "train_contam_idx": sorted(contam_idx),
        "val_idx": sorted(val_idx),
        "test_idx": sorted(test_idx),
    }


def make_p2_frozen_split(
    n_subjects: int,
    subject_names: list[str],
    seed: int = 42,
    val_ratio: float = 0.15,
    held_out_session: int = 0,
    cfg: SplitConfig | None = None,
) -> dict[str, Any]:
    """Session 0 = test; sessions 1/2 = trial-grouped train/val. Same IDs for all models."""
    if cfg is None:
        cfg = SplitConfig(protocol="P2_session", seed=seed, val_ratio=val_ratio)
    cfg.held_out_session = held_out_session
    per_subj = cfg.n_sessions * cfg.windows_per_session
    train_pool, test_idx = make_split_indices(n_subjects, cfg, subject_names)
    train_idx, val_idx = split_train_val_trial_grouped(
        train_pool,
        val_ratio,
        seed,
        n_subjects=n_subjects,
        windows_per_subject=per_subj,
        windows_per_trial=cfg.n_windows_per_trial,
    )
    for name, arr in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        assert_trial_grouped(
            arr, windows_per_subject=per_subj, windows_per_trial=cfg.n_windows_per_trial
        )
    if np.intersect1d(train_idx, val_idx).size or np.intersect1d(train_idx, test_idx).size:
        raise AssertionError("train/val/test are not disjoint")
    if np.intersect1d(val_idx, test_idx).size:
        raise AssertionError("val/test overlap")
    return {
        "protocol": "P2_v2",
        "held_out_session": int(held_out_session),
        "session_map": {"0": "test", "1_2": "train_val"},
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "subjects": list(subject_names),
        "n_subjects": int(n_subjects),
        "windows_per_trial": int(cfg.n_windows_per_trial),
        "windows_per_session": int(cfg.windows_per_session),
        "n_sessions": int(cfg.n_sessions),
        "windows_per_subject": int(per_subj),
        "n_train": int(train_idx.size),
        "n_val": int(val_idx.size),
        "n_test": int(test_idx.size),
        "train_idx": train_idx.astype(int).tolist(),
        "val_idx": val_idx.astype(int).tolist(),
        "test_idx": test_idx.astype(int).tolist(),
    }


def save_frozen_split(path: Path, payload: dict[str, Any]) -> None:
    """Atomic write: concurrent runners may write the same shared split
    file; a reader must never see a partial JSON."""
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_frozen_split(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("train_idx", "val_idx", "test_idx", "subjects"):
        if key not in payload:
            raise KeyError(f"split file missing {key}: {path}")
    return payload


def split_sha1_of(train_idx, val_idx, test_idx) -> str:
    """Content hash of a realized split: int64 indices sorted per partition,
    concatenated train+val+test, sha1 truncated to 12 hex chars.

    Single canonical implementation of the ``split_sha1`` semantics shared
    by every pipeline that writes or verifies a frozen split file, so the
    hashing rule can never drift between consumers.
    """
    blob = b"".join(
        np.sort(np.asarray(a, dtype=np.int64)).tobytes()
        for a in (train_idx, val_idx, test_idx)
    )
    return hashlib.sha1(blob).hexdigest()[:12]


def npz_signature(paths) -> str:
    """Dataset fingerprint over npz files: ``name:size;`` entries sorted by
    file name, sha1 truncated to 12 hex chars.

    Reads only names + sizes — never file contents — so it is cheap enough
    for per-fold provenance. Missing/unreadable files raise OSError:
    strict-mode callers must see a loud failure, not a fingerprint computed
    over a partial file list.
    """
    entries = sorted(
        (Path(p).name, os.path.getsize(p)) for p in paths
    )
    blob = "".join(f"{name}:{size};" for name, size in entries)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def row_signature(y_all, subject_names, offsets=None) -> str:
    """Sample-identity fingerprint of the dataset rows a split refers to.

    Unlike :func:`npz_signature` — which fingerprints per-view *files*
    (a subject's sta3d grid npz and its channel-vector npz differ in size,
    hence in signature) — this hash covers only WHO the rows are: the row
    count, the sorted subject roster, and the int64 label array. Two input
    views over the same dataset therefore produce the SAME ``row_signature``
    (view-invariant), making it the right cross-view identity check for a
    shared frozen split, while ``npz_sig`` remains a per-view content check.

    With ``offsets`` — a list of ``(lo, hi)`` row ranges aligned to
    ``subject_names`` — each subject's label slice is hashed under its
    sorted name, so even subject *concatenation order* leaves the
    signature unchanged.
    """
    y = np.asarray(y_all, dtype=np.int64)
    h = hashlib.sha1()
    h.update(f"rows:{y.size};".encode("utf-8"))
    if offsets is None:
        roster = ",".join(sorted(str(s) for s in subject_names))
        h.update(roster.encode("utf-8"))
        h.update(y.tobytes())
    else:
        if len(offsets) != len(subject_names):
            raise ValueError(
                f"offsets ({len(offsets)}) must align with "
                f"subject_names ({len(subject_names)})"
            )
        for name, (lo, hi) in sorted(
                zip(subject_names, offsets), key=lambda p: str(p[0])):
            h.update(f"{name}:".encode("utf-8"))
            h.update(y[int(lo):int(hi)].tobytes())
    return h.hexdigest()[:12]


def validate_frozen_split(
    payload: dict,
    *,
    n_windows: int,
    subject_names=None,
    protocol=None,
    npz_sig=None,
    input_kind=None,
    row_sig=None,
    seed=None,
    held_out_session=None,
    held_out_subject=None,
    leak_ratio=None,
) -> None:
    """Reject an inconsistent frozen-split payload (loaded from disk).

    Raises SystemExit with a specific reason on the first violation found,
    so every consumer applies identical rules:

    * ``train_idx`` / ``val_idx`` / ``test_idx`` must exist (an empty
      ``val_idx`` is a legal val-less freeze);
    * no duplicate index inside any partition;
    * the three partitions are pairwise disjoint;
    * every index lies in ``[0, n_windows)`` (negatives and overflow fail);
    * ``n_windows`` stored in the file, when present, equals the caller's;
    * ``subjects`` stored in the file, when both sides provide it, equals
      ``subject_names`` exactly — order-sensitive;
    * ``protocol`` stored in the file, when both sides provide it, matches
      after :func:`canonical_protocol` aliasing;
    * ``split_sha1`` stored in the file, when present, equals
      :func:`split_sha1_of` recomputed over the stored indices;
    * ``npz_sig`` stored in the file, when both sides provide it, matches —
      a mismatch means the dataset content changed under a frozen split.
      Two stored shapes are accepted: a plain string (schema<=2, one
      fingerprint for the whole file) or a dict ``{input_kind: sig}``
      (schema>=3, one fingerprint per input view). For a dict, only the
      caller's ``input_kind`` entry is authoritative — if that key is
      absent the file was written by a different view and the check is
      skipped (row/subject identity is then enforced via ``row_sig``);
    * ``row_sig`` stored in the file, when both sides provide it, equals
      :func:`row_signature` over the caller's rows — the view-invariant
      sample-identity check that lets two input views share one split file;
    * experiment/fold identity: each of ``seed``, ``held_out_session``,
      ``held_out_subject`` and ``leak_ratio``, when provided by the caller
      AND stored in the file, must be equal — this rejects a perfectly
      legal index file generated for a *different* experiment. A file that
      lacks the field is skipped, so older payloads stay consumable.

    Note for writers: new payloads should carry ``"schema": 3`` plus a
    dict-valued ``npz_sig`` and a ``row_sig`` (see :func:`row_signature`);
    readers accept both the old string and the new dict ``npz_sig`` shape.
    """

    def _die(msg: str) -> None:
        raise SystemExit(f"frozen split invalid: {msg}")

    idx: dict[str, list[int]] = {}
    for key in ("train_idx", "val_idx", "test_idx"):
        if key not in payload:
            _die(f"missing required key '{key}'")
        try:
            idx[key] = [int(i) for i in payload[key]]
        except (TypeError, ValueError) as e:
            _die(f"'{key}' is not an integer list: {e}")

    for key, arr in idx.items():
        if len(set(arr)) != len(arr):
            _die(f"duplicate indices in '{key}'")

    tr, va, te = (set(idx[k]) for k in ("train_idx", "val_idx", "test_idx"))
    overlap = (tr & va) | (tr & te) | (va & te)
    if overlap:
        _die(f"partitions overlap on {len(overlap)} index/indices "
             f"(e.g. {sorted(overlap)[:5]})")

    flat = tr | va | te
    if flat:
        lo, hi = min(flat), max(flat)
        if lo < 0 or hi >= int(n_windows):
            _die(f"index out of range [0,{int(n_windows)}): min={lo} max={hi}")

    file_n = payload.get("n_windows")
    if file_n is not None and int(file_n) != int(n_windows):
        _die(f"n_windows mismatch: file={file_n} dataset={int(n_windows)}")

    if subject_names is not None and payload.get("subjects") is not None:
        if list(payload["subjects"]) != list(subject_names):
            _die("subjects mismatch: stored list != current dataset subjects")

    if protocol is not None and payload.get("protocol") is not None:
        if canonical_protocol(payload["protocol"]) != canonical_protocol(protocol):
            _die(f"protocol mismatch: file={payload['protocol']!r} "
                 f"requested={protocol!r}")

    if payload.get("split_sha1") is not None:
        recomputed = split_sha1_of(
            idx["train_idx"], idx["val_idx"], idx["test_idx"])
        if recomputed != payload["split_sha1"]:
            _die(f"split_sha1 mismatch: file={payload['split_sha1']} "
                 f"recomputed={recomputed}")

    file_npz = payload.get("npz_sig")
    if npz_sig is not None and file_npz is not None:
        if isinstance(file_npz, dict):
            # schema>=3: per-view fingerprints keyed by input_kind. Only
            # this view's entry is authoritative for file content; a
            # missing key means another view wrote the file and sample
            # identity is enforced via row_sig/subjects, not file bytes.
            if input_kind is not None:
                view_sig = file_npz.get(str(input_kind))
                if view_sig is not None and view_sig != npz_sig:
                    _die(f"dataset content changed: "
                         f"npz_sig[{input_kind!r}] mismatch "
                         f"file={view_sig} dataset={npz_sig}")
        elif file_npz != npz_sig:
            _die("dataset content changed: npz_sig mismatch")

    file_row = payload.get("row_sig")
    if row_sig is not None and file_row is not None and file_row != row_sig:
        _die(f"sample identity changed: row_sig file={file_row} "
             f"dataset={row_sig}")

    # experiment/fold identity (audit C): a *valid* file produced for a
    # different seed/fold/rho must be rejected rather than silently
    # adopted. Every field is compared only when BOTH sides provide it —
    # a file missing the field is skipped so older payloads still load.
    def _check_field(name: str, want, conv) -> None:
        file_val = payload.get(name)
        if want is None or file_val is None:
            return
        try:
            mismatch = conv(file_val) != conv(want)
        except (TypeError, ValueError):
            mismatch = True
        if mismatch:
            _die(f"{name} mismatch: file={file_val!r} requested={want!r}")

    _check_field("seed", seed, int)
    _check_field("held_out_session", held_out_session, int)
    # schema-2 files key the P3 fold under "subject"; schema-3 uses
    # "held_out_subject". Check both: file-side fallback to "subject".
    if held_out_subject is not None:
        _fhos = payload.get("held_out_subject", payload.get("subject"))
        if _fhos is not None and str(_fhos) != str(held_out_subject):
            _die(f"held_out_subject mismatch: file={_fhos!r} "
                 f"requested={held_out_subject!r}")
    _check_field("leak_ratio", leak_ratio, float)


def claim_or_generate_split(
    path,
    generate,
    *,
    load_validate=None,
    timeout: float = 180.0,
    poll: float = 0.5,
) -> dict:
    """First-writer-wins lock for shared frozen split files.

    Two concurrent processes can both observe ``path`` missing and would
    otherwise generate *different* splits and silently diverge. The first to
    create ``<path>.claim`` (O_CREAT|O_EXCL) is the winner: it runs
    ``generate()``, applies ``load_validate`` to the result, publishes via
    :func:`save_frozen_split` ONLY if validation passed (an invalid
    payload never reaches the canonical path), deletes the claim, and
    returns the payload. Losers poll every ``poll`` seconds until
    the file appears, then :func:`load_frozen_split` it.

    * ``generate``: zero-arg callable returning the payload dict.
    * ``load_validate``: optional callable applied to every loaded payload
      (e.g. ``functools.partial(validate_frozen_split, n_windows=...)``);
      its exceptions propagate unchanged.
    * A claim file whose mtime is older than ``timeout`` after a full wait
      is treated as stale (its writer died mid-generation): it is unlinked
      and the whole flow is retried — at most 2 claim attempts before
      SystemExit.
    """
    path = Path(path)
    claim = Path(str(path) + ".claim")
    # The winner creates the claim BEFORE generate() runs — create the
    # parent dir up front so the lock itself cannot die with
    # FileNotFoundError on a missing directory (audit D).
    path.parent.mkdir(parents=True, exist_ok=True)

    def _load() -> dict:
        payload = load_frozen_split(path)
        if load_validate is not None:
            load_validate(payload)
        return payload

    for _attempt in range(2):
        if path.exists():
            return _load()
        try:
            fd = os.open(str(claim), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            fd = None
        else:
            # record the owner pid so a stale claim is diagnosable later
            os.write(fd, str(os.getpid()).encode("ascii"))
            os.close(fd)
        if fd is not None:
            # winner: generate + validate + publish; the claim must always
            # be released. Validation runs BEFORE save_frozen_split so an
            # invalid payload never lands at the canonical path — a
            # validator raise leaves no bad file behind (audit D).
            try:
                payload = generate()
                if load_validate is not None:
                    load_validate(payload)
                save_frozen_split(path, payload)
                return payload
            finally:
                try:
                    claim.unlink()
                except OSError:
                    pass
        # loser: wait for the winner to publish the split file.
        deadline = time.monotonic() + float(timeout)
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(poll)
        if path.exists():
            return _load()
        # still missing after a full wait: reclaim only a provably stale
        # claim (mtime older than the wait; a vanished claim also counts —
        # its writer died before publishing). A fresh claim means a live
        # writer holds it -> give up rather than steal.
        try:
            stale = (time.time() - claim.stat().st_mtime) > float(timeout)
        except OSError:
            stale = True
        if stale:
            try:
                claim.unlink()
            except OSError:
                pass
            continue
        break
    raise SystemExit(
        f"split claim timeout: {path} not produced within {timeout}s "
        f"(claim file: {claim})"
    )
