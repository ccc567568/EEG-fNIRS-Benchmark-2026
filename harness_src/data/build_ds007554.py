"""Build ds007554 (CMx7-MM, BIDS) into the benchmark npz schema.

Per subject x session x task -> one row per event:
  eeg     (N, 32, 600)   float32  epoch [-1,+2]s, 250Hz -> resampled 200Hz
  fnirs   (N, 11, 16, 30, 2) float32  11 lag windows of 3s @10Hz (HbO,HbR)
  label   (N, 2)         uint8    binary
  session (N,)           int64    ses index {0,1,2}
  block   (N,)           int64    task-block position within session
  stim_s  (N,)           float64  event onset

Labels:
  NB family (nback/nbackarithmetic/full): target=1, trigger=0
  MA/MI/ACT/PASS: event=1, inter-task rest windows=0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyedflib
import mne

EEG_FS_OUT = 200
EEG_PRE, EEG_POST = 1.0, 2.0
NIRS_FS = 10.0
LAG_START, LAG_STEP, N_LAG, LAG_LEN = -1.0, 2.0, 11, 30
FNIRS_SPAN = LAG_START + (N_LAG - 1) * LAG_STEP + LAG_LEN / NIRS_FS  # 21s post onset
# Rest rows are only valid if their full input support stays inside the
# pre-task segment: EEG [t-1,t+2]s and fNIRS lags [t-1,t+22]s. Each task is a
# separate recording starting ~25s before the first event, so clean rest
# times live in t in [1.0, first_onset-22] (~2s of room). Anything later
# bleeds task hemodynamics into "rest" rows (v1 bug: up to +18s into task).
REST_T_CANDIDATES = [1.0, 1.8, 2.6]     # seconds into the file

NB_TASKS = {"nback", "nbackarithmetic", "full"}        # target vs trigger
EV_TASKS = {"mentalarithmetic", "motorimagery", "activemotor", "passivemotor"}


def load_eeg(edf_path, onsets):
    f = pyedflib.EdfReader(str(edf_path))
    labels = f.getSignalLabels()
    keep = [i for i, l in enumerate(labels) if l != "Status"]
    fs = float(f.getSampleFrequencies()[keep[0]])
    x = np.stack([f.readSignal(i) for i in keep])  # (C,T)
    f.close()
    x -= x.mean(axis=0, keepdims=True)  # average reference
    return x, fs, [labels[i] for i in keep]


def load_nirs(snirf_path):
    raw = mne.io.read_raw_snirf(str(snirf_path), preload=True, verbose=False)
    hb = mne.preprocessing.nirs.beer_lambert_law(
        mne.preprocessing.nirs.optical_density(raw))
    names = hb.ch_names
    data = hb.get_data()  # (2C,T) interleaved hbr/hbo
    hbo = np.stack([data[i] for i, n in enumerate(names) if n.endswith("hbo")])
    hbr = np.stack([data[i] for i, n in enumerate(names) if n.endswith("hbr")])
    return hbo, hbr, float(hb.info["sfreq"])


def fnirs_lags(hbo, hbr, t, fs):
    """(16,T)x2 at event time t -> (11,C,30,2) or None if out of range."""
    fi = int(round(t * fs))
    fn = np.empty((N_LAG, hbo.shape[0], LAG_LEN, 2), dtype=np.float32)
    for k in range(N_LAG):
        s = fi + int((LAG_START + k * LAG_STEP) * fs)
        if s < 0 or s + LAG_LEN > hbo.shape[1]:
            return None
        fn[k, :, :, 0] = hbo[:, s : s + LAG_LEN]
        fn[k, :, :, 1] = hbr[:, s : s + LAG_LEN]
    return fn


def eeg_win(x, t, fs):
    i = int(round(t * fs))
    e0, e1 = i - int(EEG_PRE * fs), i + int(EEG_POST * fs)
    if e0 < 0 or e1 > x.shape[1]:
        return None
    return x[:, e0:e1]


def resample_axis(x, n_out):
    """(C,T)->(C,n_out) linear resample (keeps deps minimal)."""
    T = x.shape[1]
    idx = np.linspace(0, T - 1, n_out)
    i0 = np.floor(idx).astype(int)
    w = idx - i0
    i1 = np.minimum(i0 + 1, T - 1)
    return x[:, i0] * (1 - w) + x[:, i1] * w


def build_task(sess_dir: Path, task: str, ses_idx: int):
    eeg_p = sess_dir / "eeg" / f"{sess_dir.parent.name}_{sess_dir.name}_task-{task}_eeg.edf"
    nir_p = sess_dir / "nirs" / f"{sess_dir.parent.name}_{sess_dir.name}_task-{task}_nirs.snirf"
    ev_p = sess_dir / "eeg" / f"{sess_dir.parent.name}_{sess_dir.name}_task-{task}_events.tsv"
    if not (eeg_p.exists() and nir_p.exists() and ev_p.exists()):
        return []
    ev = np.genfromtxt(ev_p, delimiter="\t", names=True, dtype=None, encoding=None)
    onsets = np.atleast_1d(ev["onset"]).astype(float)
    types = np.atleast_1d(ev["trial_type"]).astype(str)
    eeg, efs, _ = load_eeg(eeg_p, onsets)
    hbo, hbr, nfs = load_nirs(nir_p)

    rows = []
    def emit(t, label):
        ew = eeg_win(eeg, t, efs)
        fn = fnirs_lags(hbo, hbr, t, nfs)
        if ew is None or fn is None:
            return
        rows.append(dict(eeg=resample_axis(ew, int((EEG_PRE + EEG_POST) * EEG_FS_OUT)),
                         fnirs=fn, label=label, stim_s=float(t),
                         fnirs_end_s=float(
                             t + (LAG_START + (N_LAG - 1) * LAG_STEP)
                             + LAG_LEN / NIRS_FS)))

    def emit_rest(t):
        """Rest row only when the whole support window is pre-task."""
        fn_end = t + (LAG_START + (N_LAG - 1) * LAG_STEP) + LAG_LEN / NIRS_FS
        if t - EEG_PRE < 0 or fn_end > onsets[0]:
            return 0
        emit(t, 0)
        return 1

    dur_eeg = eeg.shape[1] / efs
    task_start = onsets[0] if len(onsets) else 0.0
    task_end = onsets[-1] + 2.0 if len(onsets) else dur_eeg

    if task in NB_TASKS:
        for t, ty in zip(onsets, types):
            if ty == "target":
                emit(t, 1)
            elif ty == "trigger":
                emit(t, 0)
    else:
        for t, ty in zip(onsets, types):
            if ty == "target":
                emit(t, 1)
        # strict rest: only candidates whose fNIRS lag tail stays < first onset
        n_rest = sum(emit_rest(t) for t in REST_T_CANDIDATES)
        if n_rest == 0:
            print(f'  {task}: no clean rest window (task_start={task_start:.1f})',
                  flush=True)
    return rows


def build_subject(sub_dir: Path):
    rows = []
    for ses_idx, ses_dir in enumerate(sorted(sub_dir.glob("ses-*"))):
        # task order within session from file order is arbitrary; use block idx
        tasks = sorted(p.name.split("task-")[1].split("_")[0]
                       for p in (ses_dir / "eeg").glob("*_eeg.edf"))
        for bi, task in enumerate(tasks):
            for r in build_task(ses_dir, task, ses_idx):
                r["task"] = task
                r["session"] = ses_idx
                r["block"] = bi
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/cephfs/mnt2/czc26/data/raw/ds007554")
    ap.add_argument("--out", default="/cephfs/mnt2/czc26/data/STA-Net_processed/ds007554")
    ap.add_argument("--subs", default=None, help="e.g. 001-030 or 004")
    ap.add_argument("--per-task-npz", action="store_true",
                    help="one npz per subject x task (default: per subject all tasks)")
    args = ap.parse_args()

    out_root = Path(args.out)
    subs = sorted(Path(args.raw).glob("sub-*"))
    for sub_dir in subs:
        sid = sub_dir.name.split("-")[1]
        if args.subs and sid != args.subs.lstrip("0") and sid != args.subs:
            if "-" in args.subs:
                lo, hi = args.subs.split("-")
                if not (int(lo) <= int(sid) <= int(hi)):
                    continue
            else:
                continue
        try:
            rows = build_subject(sub_dir)
        except Exception as e:
            print(f"{sub_dir.name} FAIL {e}", flush=True)
            continue
        if not rows:
            print(f"{sub_dir.name} no rows", flush=True)
            continue
        if args.per_task_npz:
            by_task = {}
            for r in rows:
                by_task.setdefault(r["task"], []).append(r)
            for task, trs in by_task.items():
                _write(out_root / task.upper() / "model_input_no3d" / f"S{int(sid):02d}.npz", trs)
                print(f"{sub_dir.name} {task} n={len(trs)}", flush=True)
        else:
            _write(out_root / "model_input_no3d" / f"S{int(sid):02d}.npz", rows)
            print(f"{sub_dir.name} n={len(rows)}", flush=True)


def _write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lab = np.zeros((len(rows), 2), dtype=np.uint8)
    lab[np.arange(len(rows)), [r["label"] for r in rows]] = 1
    np.savez_compressed(
        path,
        eeg=np.stack([r["eeg"] for r in rows]),
        fnirs=np.stack([r["fnirs"] for r in rows]),
        label=lab,
        session=np.asarray([r["session"] for r in rows]),
        block=np.asarray([r["block"] for r in rows]),
        fnirs_end_s=np.asarray([r["fnirs_end_s"] for r in rows]),
        stim_s=np.asarray([r["stim_s"] for r in rows]),
        task=np.asarray([r["task"] for r in rows]),
    )


if __name__ == "__main__":
    sys.exit(main())
