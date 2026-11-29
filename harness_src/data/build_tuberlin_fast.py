#!/usr/bin/env python3
"""Build benchmark npz for TU-Berlin cognitive n-back and DSR tasks.

Schema matches existing WG/model_input_no3d npz:
  eeg   (N, 28, 600)      float32  epoch [-1, +2]s @200Hz around each stimulus
  fnirs (N, 11, 36, 30, 2) float32  11 lag windows of 3s @10Hz, offsets -1..+19s
                                    covering [-1, +22]s relative to stimulus
  label (N, C)            uint8    one-hot (nback: 3 difficulties; dsr: Go/No-go)
  session (N,)            int64    recording session {0,1,2} via >30s ISI gaps
  block   (N,)            int64    marker-delimited block index
  is_target (N,)          int64    nback only: 1=target,0=nontarget (0-back: all 1)
  stim_s  (N,)            float64  stimulus onset in seconds

fNIRS baseline: subtract mean of [-6,-1]s pre-window from epoch [-6,+22]s.
Rows whose fNIRS tail crosses into the next block's stimuli are dropped.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import scipy.io as io

EEG_FS = 200
NIRS_FS = 10
EEG_CH_DROP = {"TP9", "TP10", "HEOG", "VEOG", "EOG", "HEOG_L", "HEOG_R"}

# windows
EEG_PRE, EEG_POST = 1.0, 2.0          # [-1, +2]s -> 600 samples
FNIRS_EPOCH_PRE, FNIRS_EPOCH_POST = 6.0, 22.0   # epoch for baseline
FNIRS_BASE_END = 1.0                  # baseline = epoch [-6,-1]s
LAG_START, LAG_STEP, N_LAG, LAG_LEN = -1.0, 2.0, 11, 30  # offsets -1..+19, 3s each

# marker codes
NB_SESS = {112: 0, 128: 2, 144: 3}          # code -> difficulty
NB_STIM = {16: (0, 1), 48: (2, 1), 64: (2, 0), 80: (3, 1), 96: (3, 0)}  # code -> (difficulty,is_target)
DSR_SESS = {48}
DSR_STIM = {16: 1, 32: 0}                    # Go / No-go
GAP_S = 30.0


def clab_keep(cnt):
    clab = []
    for c in np.asarray(cnt["clab"]).ravel():
        m = re.findall(r"'([A-Za-z0-9_]+)'", str(c))
        clab.append(m[0] if m else str(c).strip())
    keep = [i for i, c in enumerate(clab) if c not in EEG_CH_DROP]
    return np.asarray(keep), [clab[i] for i in keep]


def load_eeg(task_dir: Path, task: str):
    cnt = io.loadmat(task_dir / f"cnt_{task}.mat")[f"cnt_{task}"][0, 0]
    mrk = io.loadmat(task_dir / f"mrk_{task}.mat")[f"mrk_{task}"][0, 0]
    x = np.asarray(cnt["x"], dtype=np.float64)          # (T, 30)
    keep, names = clab_keep(cnt)
    x = x[:, keep]                                       # (T, 28)
    times_ms = np.asarray(mrk["time"]).ravel()
    desc = np.asarray(mrk["event"][0, 0]["desc"]).ravel().astype(int)
    return x, times_ms / 1000.0, desc, names


def _scalar_field(struct, name):
    v = struct[name]
    while isinstance(v, np.ndarray) and (v.dtype == object or v.dtype.names is not None or v.size == 1):
        if v.dtype.names is not None:
            v = v[0, 0] if v.shape else v[()]
            continue
        v = v.ravel()[0]
    return np.asarray(v)


def load_nirs(task_dir: Path, task: str):
    cnt = io.loadmat(task_dir / f"cnt_{task}.mat")[f"cnt_{task}"][0, 0]
    names = cnt.dtype.names or ()
    if "oxy" in names and "deoxy" in names:
        oxy = _scalar_field(cnt["oxy"][0, 0], "x")
        deoxy = _scalar_field(cnt["deoxy"][0, 0], "x")
        oxy = np.asarray(oxy, dtype=np.float64)
        deoxy = np.asarray(deoxy, dtype=np.float64)
    else:
        raise RuntimeError(f"cannot locate oxy/deoxy fields: {names}")
    if oxy.shape[0] == 36 and oxy.shape[1] != 36:
        oxy = oxy.T
    if deoxy.shape[0] == 36 and deoxy.shape[1] != 36:
        deoxy = deoxy.T
    return oxy, deoxy


def session_of(times_s, n):
    """session id per stimulus from >30s gaps in event stream."""
    sess = np.zeros(n, dtype=np.int64)
    s = 0
    for i in range(1, n):
        if times_s[i] - times_s[i - 1] > GAP_S:
            s += 1
        sess[i] = s
    return sess


def build_subject(eeg_dir, nirs_dir, vp, task):
    x, times_s, desc, ch_names = load_eeg(eeg_dir / f"VP{vp:03d}-EEG", task)
    oxy, deoxy = load_nirs(nirs_dir / f"VP{vp:03d}-NIRS", task)

    is_sess = np.isin(desc, list(NB_SESS) if task == "nback" else list(DSR_SESS))
    block = np.full(len(desc), -1, dtype=np.int64)
    b = -1
    for i in range(len(desc)):
        if is_sess[i]:
            b += 1
        block[i] = b
    sess = session_of(times_s, len(desc))

    rows = []
    for i in range(len(desc)):
        if is_sess[i]:
            continue
        code = int(desc[i])
        t = times_s[i]
        # next block marker time (to guard fnirs tail bleed)
        nxt = np.where(is_sess[i + 1 :] & (np.arange(len(desc))[i + 1 :] > i))[0]
        next_mark_t = times_s[i + 1 + nxt[0]] if nxt.size else np.inf

        ei = int(round(t * EEG_FS))
        e0, e1 = ei - int(EEG_PRE * EEG_FS), ei + int(EEG_POST * EEG_FS)
        if e0 < 0 or e1 > x.shape[0]:
            continue

        fi = int(round(t * NIRS_FS))
        f0 = fi - int(FNIRS_EPOCH_PRE * NIRS_FS)
        f1 = fi + int(FNIRS_EPOCH_POST * NIRS_FS)
        if f0 < 0 or f1 > oxy.shape[0]:
            continue
        if t + FNIRS_EPOCH_POST > next_mark_t - 0.5:
            continue  # tail bleeds into next block's stimuli

        base = slice(f0, f0 + int((FNIRS_EPOCH_PRE - FNIRS_BASE_END) * NIRS_FS))
        o_ep = oxy[f0:f1] - oxy[base].mean(axis=0, keepdims=True)
        d_ep = deoxy[f0:f1] - deoxy[base].mean(axis=0, keepdims=True)

        fn = np.empty((N_LAG, o_ep.shape[1], LAG_LEN, 2), dtype=np.float32)
        ok = True
        for k in range(N_LAG):
            s = int((FNIRS_EPOCH_PRE + LAG_START + k * LAG_STEP) * NIRS_FS)
            seg_o = o_ep[s : s + LAG_LEN]
            seg_d = d_ep[s : s + LAG_LEN]
            if seg_o.shape[0] != LAG_LEN:
                ok = False
                break
            fn[k, :, :, 0] = seg_o.T
            fn[k, :, :, 1] = seg_d.T
        if not ok:
            continue

        if task == "nback":
            diff, tgt = NB_STIM[code]
            label = {0: 0, 2: 1, 3: 2}[diff]   # difficulty literal -> class idx
        else:
            label = DSR_STIM[code]
            tgt = -1
        rows.append(dict(
            eeg=x[e0:e1].T.astype(np.float32),
            fnirs=fn,
            label=label, session=sess[i], block=block[i],
            is_target=tgt, stim_s=t,
        ))

    if not rows:
        raise RuntimeError(f"VP{vp:03d} {task}: no usable stimuli")

    n_cls = 3 if task == "nback" else 2
    lab = np.zeros((len(rows), n_cls), dtype=np.uint8)
    lab[np.arange(len(rows)), [r["label"] for r in rows]] = 1
    out = dict(
        eeg=np.stack([r["eeg"] for r in rows]),
        fnirs=np.stack([r["fnirs"] for r in rows]),
        label=lab,
        session=np.asarray([r["session"] for r in rows], dtype=np.int64),
        block=np.asarray([r["block"] for r in rows], dtype=np.int64),
        is_target=np.asarray([r["is_target"] for r in rows], dtype=np.int64),
        stim_s=np.asarray([r["stim_s"] for r in rows], dtype=np.float64),
    )
    return out, ch_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/cephfs/mnt2/czc26/data/raw/tuberlin_cognitive/extracted")
    ap.add_argument("--out", default="/cephfs/mnt2/czc26/data/STA-Net_processed/datasetB")
    ap.add_argument("--task", choices=["nback", "dsr"], required=True)
    ap.add_argument("--subs", default="1-26")
    args = ap.parse_args()

    eeg_dir = Path(args.raw) / "eeg"
    nirs_dir = Path(args.raw) / "nirs"
    lo, hi = args.subs.split("-")
    out_dir = Path(args.out) / ("NBACK" if args.task == "nback" else "DSR") / "model_input_no3d"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for vp in range(int(lo), int(hi) + 1):
        try:
            out, ch = build_subject(eeg_dir, nirs_dir, vp, args.task)
        except Exception as e:
            print(f"VP{vp:03d} FAIL {e}", flush=True)
            manifest.append(dict(vp=vp, ok=False, err=str(e)))
            continue
        np.savez_compressed(out_dir / f"VP{vp:03d}.npz", **out)
        cls = out["label"].argmax(-1)
        sess_counts = {int(s): int((out["session"] == s).sum()) for s in np.unique(out["session"])}
        manifest.append(dict(
            vp=vp, ok=True, n=len(cls),
            cls_dist=np.bincount(cls).tolist(),
            sessions=sess_counts, n_blocks=int(out["block"].max()) + 1,
        ))
        print(f"VP{vp:03d} ok n={len(cls)} cls={np.bincount(cls).tolist()} sess={sess_counts}", flush=True)

    import json
    mpath = out_dir.parent / f"manifest_{args.task}.json"
    mpath.write_text(json.dumps(manifest, indent=2))
    print("manifest ->", mpath, flush=True)


if __name__ == "__main__":
    sys.exit(main())
