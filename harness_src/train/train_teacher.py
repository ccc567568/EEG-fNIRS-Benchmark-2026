#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset

from src.data.dataset import DatasetSpec, EEGfNIRSDataset, collate_batch
from src.data.paths import resolve_data_root
from src.data.splits import (
    SplitConfig,
    canonical_protocol,
    claim_or_generate_split,
    flat_group_ids,
    load_frozen_split,
    make_e2_dep_split,
    make_p1_split_rowrandom,
    make_p1_trial_holdout,
    make_p2_frozen_split,
    make_p2_split_sessionaware,
    make_split_indices,
    npz_signature,
    split_sha1_of,
    split_train_val,
    split_train_val_trial_grouped,
    validate_frozen_split,
)
import src.data.splits as _splits_mod
from src.data.splits import trial_codes as _trial_codes
from src.data.splits import trial_grouped_val as _trial_grouped_val
from src.models.teachers import TEACHER_REGISTRY, create_teacher

CHANNEL_TEACHERS = {"mstfdn", "caal", "asac_net"}


def _is_channel_teacher(name: str) -> bool:
    cls = TEACHER_REGISTRY.get(name.lower().replace("-", "_"))
    return getattr(cls, "input_kind", None) == "channels" or name in CHANNEL_TEACHERS


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pearson_r_safe(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = torch.nan_to_num(x.float())
    y = torch.nan_to_num(y.float())
    mx = x.mean(dim=1, keepdim=True)
    my = y.mean(dim=1, keepdim=True)
    xm, ym = x - mx, y - my
    num = (xm * ym).mean(dim=1)
    den = x.std(dim=1) * y.std(dim=1) + eps
    r = torch.abs(num / den).mean()
    return torch.nan_to_num(r, nan=1.0, posinf=1.0, neginf=1.0)


def _autocast(enabled: bool):
    """torch>=2.4 uses torch.amp.autocast('cuda'); 2.0 uses torch.cuda.amp.autocast.

    bf16, not fp16: several teachers (caal/asac_net/efnet/mstfdn/fusion
    baselines) overflow fp16 on ds007554 inputs (attention scores / SSM
    recurrences > 65504 -> NaN loss -> zero train batches). bf16 keeps fp32's
    exponent range so AMP stays on without per-model guards.
    """
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        try:
            return torch.amp.autocast("cuda", enabled=enabled, dtype=torch.bfloat16)
        except TypeError:
            pass
    return torch.cuda.amp.autocast(enabled=enabled, dtype=torch.bfloat16)


def _grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _as_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)


def make_loader(
    ds,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int,
) -> DataLoader:
    kwargs: dict = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "collate_fn": collate_batch,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = max(2, int(prefetch_factor))
        kwargs["worker_init_fn"] = _worker_init
    return DataLoader(ds, **kwargs)


def macro_f1(pred: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    scores = []
    for c in range(n_classes):
        tp = float(np.sum((pred == c) & (y == c)))
        fp = float(np.sum((pred == c) & (y != c)))
        fn = float(np.sum((pred != c) & (y == c)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def _run_batches(
    model,
    opt,
    scaler,
    eeg_b: torch.Tensor,
    fnirs_b: torch.Tensor,
    labels: torch.Tensor,
    use_amp: bool,
    train: bool,
    aux_weight: float = 1.0,
) -> tuple[float, int, int]:
    if train:
        opt.zero_grad(set_to_none=True)
    with _autocast(use_amp):
        out = model.forward_mm(eeg_b, fnirs_b)
        custom_loss = getattr(model, "compute_loss", None)
        if custom_loss is not None:
            loss = custom_loss(out, labels)
        else:
            loss = F.cross_entropy(out.logits, labels)
        aux = out.aux or {}
        if "align_loss" in aux:
            loss = loss + aux_weight * aux["align_loss"]
        if "alignment_loss" in aux:
            lam = aux.get("lambda_align", 1.0)
            lam = 1.0 if lam is None else float(lam)
            al = aux["alignment_loss"]
            if torch.isfinite(al).all():
                loss = loss + aux_weight * lam * al
        if aux.get("eeg_logits") is not None:
            loss = loss + aux_weight * F.cross_entropy(aux["eeg_logits"], labels)
    if train:
        if not bool(torch.isfinite(loss.detach()).all()):
            bs0 = int(labels.size(0))
            correct0 = int((out.logits.detach().argmax(1) == labels).sum().item())
            return float("nan"), correct0, bs0
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    bs = int(labels.size(0))
    correct = int((out.logits.detach().argmax(1) == labels).sum().item())
    loss_f = float(loss.detach().float().item()) if torch.isfinite(loss.detach()).all() else float("nan")
    return loss_f, correct, bs


@torch.no_grad()
def _eval_split(
    model,
    *,
    arrays: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    loader: DataLoader | None,
    batch_size: int,
    use_amp: bool,
    n_classes: int,
    want_preds: bool = False,
):
    """Return (mean CE, accuracy, macro-F1) [+ (y_true, y_pred)]. Never used for train."""
    model.eval()
    loss_sum = 0.0
    preds: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []

    def _one(eeg, fnirs, y):
        nonlocal loss_sum
        with _autocast(use_amp):
            out = model.forward_mm(eeg, fnirs)
            loss = F.cross_entropy(out.logits, y, reduction="sum")
        loss_sum += float(loss.item())
        pred = out.logits.argmax(1).detach().cpu().numpy()
        preds.append(pred)
        labels_all.append(y.detach().cpu().numpy())

    if arrays is not None:
        eeg, fnirs, y = arrays
        dev = next(model.parameters()).device
        n = int(y.size(0))
        for start in range(0, n, batch_size):
            sl = slice(start, start + batch_size)
            eeg_b, fnirs_b, y_b = eeg[sl], fnirs[sl], y[sl]
            if eeg_b.device != dev:
                eeg_b = eeg_b.to(dev, non_blocking=True)
                fnirs_b = fnirs_b.to(dev, non_blocking=True)
                y_b = y_b.to(dev, non_blocking=True)
            _one(eeg_b, fnirs_b, y_b)
    elif loader is not None:
        for batch in loader:
            _one(
                batch["eeg"].to(next(model.parameters()).device),
                batch["fnirs"].to(next(model.parameters()).device),
                batch["label"].to(next(model.parameters()).device),
            )
    else:
        return 0.0, 0.0, 0.0
    y_np = np.concatenate(labels_all) if labels_all else np.zeros(0, dtype=np.int64)
    p_np = np.concatenate(preds) if preds else np.zeros(0, dtype=np.int64)
    n = max(1, int(y_np.size))
    acc = float(np.mean(p_np == y_np)) if y_np.size else 0.0
    f1 = macro_f1(p_np, y_np, n_classes)
    if want_preds:
        return loss_sum / n, acc, f1, y_np, p_np
    return loss_sum / n, acc, f1


def _channel_kwargs(eeg0, fnirs0) -> dict[str, int]:
    """eeg0: (C,T) channels view; fnirs0: (lag,C,T,2)."""
    if eeg0.ndim == 2:
        n_eeg_ch, n_time_eeg = int(eeg0.shape[0]), int(eeg0.shape[1])
    else:
        n_eeg_ch, n_time_eeg = int(eeg0.shape[-2]), int(eeg0.shape[-1])
    if fnirs0.ndim == 4:
        n_fnirs_ch, n_time_fnirs = int(fnirs0.shape[1]), int(fnirs0.shape[2])
    else:
        n_fnirs_ch, n_time_fnirs = int(fnirs0.shape[-3]), int(fnirs0.shape[-2])
    return {
        "n_eeg_ch": n_eeg_ch,
        "n_fnirs_ch": n_fnirs_ch,
        "n_time_eeg": n_time_eeg,
        "n_time_fnirs": n_time_fnirs,
    }


def _apply_frozen_subjects(ds: EEGfNIRSDataset, names: list[str]) -> None:
    by = {p.stem: p for p in ds.paths}
    missing = [n for n in names if n not in by]
    if missing:
        raise FileNotFoundError(f"split subjects missing under {ds.spec.npz_dir}: {missing[:8]}")
    ds.paths = [by[n] for n in names]


def _row_signature(y_all, subject_names, offsets=None) -> str:
    """Row-identity fingerprint: subject order + per-row labels (+offsets).

    Audit issue A: npz bytes differ across input views (channels vs sta3d),
    so file-size signatures cannot carry cross-view sample identity — the
    label row sequence can. Delegates to ``splits.row_signature`` once that
    rollout lands; the inline fallback below keeps identical semantics
    (sha1[:12] over names|offsets|labels) in the meantime.
    """
    fn = getattr(_splits_mod, "row_signature", None)
    if fn is not None:
        return fn(y_all, subject_names, offsets)
    blob = ";".join(str(s) for s in subject_names).encode("utf-8") + b"|"
    if offsets is not None:
        blob += np.ascontiguousarray(np.asarray(offsets), dtype=np.int64).tobytes() + b"|"
    blob += np.ascontiguousarray(np.asarray(y_all), dtype=np.int64).tobytes()
    return hashlib.sha1(blob).hexdigest()[:12]


def _validate_frozen(payload: dict, **kw) -> None:
    """validate_frozen_split + forward-compatible schema-3 checks.

    splits.py is gaining ``input_kind`` / ``row_sig`` / ``seed`` /
    ``held_out_session`` / ``held_out_subject`` / ``leak_ratio`` kwargs.
    While that rollout is in flight, any kwarg the installed signature does
    not declare is enforced inline here with the same "when both sides
    provide" semantics, so both validator versions apply identical
    effective rules at every call site.
    """
    params = inspect.signature(validate_frozen_split).parameters
    has_var_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
    passthrough = kw if has_var_kw else {
        k: v for k, v in kw.items() if k in params}
    accepted = set(passthrough)
    stored_sig = payload.get("npz_sig")
    if "input_kind" not in accepted and isinstance(stored_sig, dict):
        # Pre-schema-3 validator: its plain npz_sig string compare would
        # false-reject a per-view dict. Check our own view entry below.
        passthrough = {k: v for k, v in passthrough.items() if k != "npz_sig"}
        accepted.discard("npz_sig")
    validate_frozen_split(payload, **passthrough)

    def _die(msg: str) -> None:
        raise SystemExit(f"frozen split invalid: {msg}")

    def _unchecked(k: str) -> bool:
        return (k not in accepted and kw.get(k) is not None
                and payload.get(k) is not None)

    if _unchecked("seed") and int(payload["seed"]) != int(kw["seed"]):
        _die(f"seed mismatch: file={payload['seed']} run={kw['seed']}")
    if _unchecked("held_out_session") \
            and int(payload["held_out_session"]) != int(kw["held_out_session"]):
        _die(f"held_out_session mismatch: file={payload['held_out_session']} "
             f"run={kw['held_out_session']}")
    _f_hos = payload.get("held_out_subject", payload.get("subject"))
    if "held_out_subject" not in accepted \
            and kw.get("held_out_subject") is not None \
            and _f_hos is not None \
            and str(_f_hos) != str(kw["held_out_subject"]):
        _die(f"held_out_subject mismatch: file={_f_hos!r} "
             f"run={kw['held_out_subject']!r}")
    if _unchecked("leak_ratio") \
            and float(payload["leak_ratio"]) != float(kw["leak_ratio"]):
        _die(f"leak_ratio mismatch: file={payload['leak_ratio']} "
             f"run={kw['leak_ratio']}")
    if _unchecked("row_sig") and str(payload["row_sig"]) != str(kw["row_sig"]):
        _die("row_sig mismatch: dataset row identity changed")
    if "input_kind" not in accepted and kw.get("npz_sig") is not None \
            and isinstance(stored_sig, dict):
        mine = stored_sig.get(kw.get("input_kind"))
        if mine is not None and mine != kw["npz_sig"]:
            _die(f"npz_sig[{kw.get('input_kind')}] mismatch: "
                 "dataset content changed")


def _code_signature() -> str:
    """Fingerprint of the code that produced a result row (audit issue E):
    sha1[:12] over ``relpath:sha1[:8]`` entries covering the teacher
    implementations plus the split/dataset/training entry points."""
    root = Path(__file__).resolve().parents[2]
    targets: set[Path] = set()
    tdir = root / "src" / "models" / "teachers"
    if tdir.is_dir():
        targets.update(tdir.glob("*.py"))
    for rel in ("src/train/train_teacher.py",
                "src/data/splits.py",
                "src/data/dataset.py"):
        p = root / rel
        if p.exists():
            targets.add(p)
    parts = []
    for p in sorted(targets):
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            rel = p.name
        parts.append(f"{rel}:{hashlib.sha1(p.read_bytes()).hexdigest()[:8]}")
    return hashlib.sha1(";".join(parts).encode("utf-8")).hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/teacher_stanet.yaml")
    parser.add_argument("--subject", default=None, help="Single subject id, e.g. S01 or VP001")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--protocol",
        default=None,
        help="P1_trial | P2_session | P3_loso | window_random_leakage (default from config)",
    )
    parser.add_argument("--held-out-session", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--min-epochs", type=int, default=None)
    parser.add_argument("--monitor", choices=("val_loss", "val_acc", "val_f1"), default=None,
                        help="Checkpoint/early-stop metric (default val_loss; val_f1/val_acc are useful for small validation sets)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-val", action="store_true", help="Disable validation/early stopping")
    parser.add_argument("--two-stage", action="store_true", help="Stage2: retrain E* epochs on train+val")
    parser.add_argument("--no-two-stage", action="store_true")
    parser.add_argument("--fnirs-only", action="store_true",
                        help="M4 arm: train only the model's own fNIRS pathway"
                             " (mirror of --eeg-only)")
    parser.add_argument("--fixed-epoch-test", action="store_true",
                        help="M5 Tier-A control: with patience 0 the loop trains exactly"
                             " --epochs epochs; this flag makes the test use the FINAL-epoch"
                             " model instead of the best-val checkpoint, so validation cannot"
                             " influence model selection at all.")
    parser.add_argument("--row-tag-json", default=None,
                        help="JSON object merged verbatim into the result row (audit tags)")
    parser.add_argument("--stage2-epochs", type=int, default=None, help="Override E* (default = stage1 best epoch)")
    parser.add_argument("--max-subjects", type=int, default=None, help="Use first N subjects only")
    parser.add_argument("--eeg-only", action="store_true", help="Train EEG-only variant (no fNIRS)")
    parser.add_argument("--split-file", default=None, help="Frozen P2_v2 JSON with train/val/test IDs")
    parser.add_argument("--write-split-file", default=None, help="Write computed frozen split JSON")
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument("--result-json", default=None)
    parser.add_argument(
        "--gpu-cache",
        choices=("auto", "on", "off"),
        default="auto",
        help="Cache train/val tensors on GPU if VRAM allows (never cache test during train)",
    )
    parser.add_argument("--no-gpu-cache", action="store_true", help="Alias for --gpu-cache off")
    parser.add_argument("--sanity", action="store_true", help="Short run: 40 epochs, no stage2, no test until end")
    parser.add_argument("--runs-jsonl", default="logs/runs.jsonl",
                        help="Append one declarative result line per run here")
    args = parser.parse_args()

    # shared-split contract: --split-file is load-or-write. If the canonical
    # file exists, indices are loaded verbatim (torch + classical arms
    # consume the SAME realized arrays). If it is missing we still compute
    # our own indices, but publication goes through claim_or_generate_split
    # at the write point below — first writer wins; a concurrent loser
    # adopts the canonical file's indices instead of training on its own.
    if args.split_file and not Path(args.split_file).exists():
        args.write_split_file = args.split_file
        args.split_file = None

    cfg = load_config(Path(args.config))
    teacher_cfg = cfg.get("teacher", {}) or {}
    teacher_name = str(teacher_cfg.get("name", "sta_net"))
    input_kind = str(teacher_cfg.get("input_kind", "sta3d"))
    _decl_kind = getattr(
        TEACHER_REGISTRY.get(teacher_name.lower().replace("-", "_")), "input_kind", None
    )
    if _decl_kind and "input_kind" not in teacher_cfg:
        input_kind = _decl_kind
    epochs = args.epochs if args.epochs is not None else int(cfg.get("epochs", 300))
    if args.sanity:
        epochs = min(epochs, 40)
    protocol = args.protocol or str(cfg.get("protocol", "P2_session"))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    seed_everything(seed)
    code_sig = _code_signature()
    lr = float(args.lr if args.lr is not None else cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    patience = int(args.patience if args.patience is not None else cfg.get("patience", 50))
    monitor = str(args.monitor or cfg.get("monitor", "val_loss"))
    min_epochs = int(args.min_epochs if args.min_epochs is not None else cfg.get("min_epochs", 1))
    val_ratio = 0.0 if args.no_val else float(cfg.get("val_ratio", 0.15))
    aux_weight = float(cfg.get("aux_weight", 1.0))
    n_classes = int(cfg.get("n_classes", 2))
    two_stage = (args.two_stage or _as_bool(cfg.get("two_stage"), False)) and not args.no_two_stage and not args.sanity
    pair_shuffle = _as_bool(cfg.get("pair_shuffle"), False)
    label_shuffle = _as_bool(cfg.get("label_shuffle"), False)
    swap_frac = 0.0
    pair_stats = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(
        f"device={device} teacher={teacher_name} input_kind={input_kind} "
        f"epochs={epochs} subject={args.subject} protocol={protocol} lr={lr} seed={seed} "
        f"p2_v2=1 two_stage={int(two_stage)} sanity={int(args.sanity)}",
        flush=True,
    )

    spec = DatasetSpec(
        dataset=cfg["dataset"],
        task=cfg["task"],
        input_kind=input_kind,
        data_root=resolve_data_root(cfg.get("data_root")),
    )
    ds = EEGfNIRSDataset(spec)
    if args.subject and protocol != "P3_loso":
        paths = [p for p in ds.paths if p.stem == args.subject]
        if not paths:
            raise FileNotFoundError(f"Subject {args.subject} not found under {spec.npz_dir}")
        ds.paths = paths
    if args.max_subjects:
        ds.paths = ds.paths[: int(args.max_subjects)]

    split_payload = None
    if args.split_file:
        split_payload = load_frozen_split(Path(args.split_file))
        _fp = split_payload.get("protocol")
        if _fp and canonical_protocol(_fp) != canonical_protocol(protocol):
            raise SystemExit(
                f"frozen split protocol {_fp!r} (canonical "
                f"{canonical_protocol(_fp)!r}) != cfg {protocol!r} — "
                f"refusing to consume {args.split_file}")
        _apply_frozen_subjects(ds, [str(s) for s in split_payload["subjects"]])
        # SYS-09: a frozen split must see the same files the split was
        # written against — any unreadable npz is a hard failure, not a
        # silent sample-identity change.
        ds.strict_loading = True
    elif _as_bool(cfg.get("strict_npz"), False):
        ds.strict_loading = True

    n_windows = ds.preload()
    subject_names = [p.stem for p in ds.paths]
    eeg_np, fnirs_np, y_np = ds.window_arrays()
    # Fold identity resolved before validation (audit issue C): the file's
    # claimed seed/fold/leak_ratio is checked against what THIS job asked
    # for, not just its index sanity. CLI > frozen file > session 0.
    held = args.held_out_session
    if held is None:
        held = int(split_payload.get("held_out_session", 0)) if split_payload else 0
    held_out_subject = args.subject if protocol == "P3_loso" else None
    if split_payload is not None:
        # Single shared validator — one rule for every frozen-split
        # consumer: protocol, n_windows, subjects (order-sensitive),
        # per-view npz fingerprint, label-row identity (cross-view sample
        # identity), fold identity and stored split_sha1. Runs after
        # preload because n_windows and y_np only exist then; the cheap
        # protocol check above still fails fast before loading.
        _validate_frozen(
            split_payload,
            n_windows=n_windows,
            subject_names=subject_names,
            protocol=protocol,
            npz_sig=npz_signature(ds.paths),
            input_kind=input_kind,
            row_sig=_row_signature(y_np, subject_names),
            seed=seed,
            held_out_session=held,
            held_out_subject=held_out_subject,
            leak_ratio=(float(cfg.get("leak_ratio", 0.0))
                        if protocol == "E2_dep" else None),
        )

    # session-aware datasets (nback/dsr/ds007554 npz carry per-row session ids)
    try:
        with np.load(ds.paths[0]) as _z0:
            has_session_ids = "session" in _z0.files
    except Exception:
        has_session_ids = False
    sess_list = block_list = None
    group_of = None
    if has_session_ids:
        sess_list, block_list = ds.session_arrays()
        # flat composite (subject, trial) group id per row — used for
        # trial-grouped validation splits (P1_trial/P3) and E2/E4 bookkeeping
        group_of = flat_group_ids(sess_list, block_list)

    split_cfg = SplitConfig(
        protocol=protocol,  # type: ignore[arg-type]
        seed=seed,
        val_ratio=val_ratio,
    )
    split_cfg.held_out_session = held
    if held_out_subject:
        split_cfg.held_out_subject = held_out_subject

    if split_payload is not None:
        train_idx = np.asarray(split_payload["train_idx"], dtype=np.int64)
        val_idx = np.asarray(split_payload["val_idx"], dtype=np.int64)
        test_idx = np.asarray(split_payload["test_idx"], dtype=np.int64)
        print(
            f"loaded_split={args.split_file} protocol={split_payload.get('protocol')} "
            f"n_train={len(train_idx)} n_val={len(val_idx)} n_test={len(test_idx)}",
            flush=True,
        )
    else:
        if protocol == "P2_session" and not args.no_val:
            if sess_list is not None:
                split_payload = make_p2_split_sessionaware(
                    sess_list,
                    subject_names=subject_names,
                    held_out_session=int(held),
                    seed=seed,
                    val_ratio=val_ratio,
                    groups=block_list,
                )
            else:
                split_payload = make_p2_frozen_split(
                    n_subjects=len(ds.paths),
                    subject_names=subject_names,
                    seed=seed,
                    val_ratio=val_ratio,
                    held_out_session=int(held),
                    cfg=split_cfg,
                )
            train_idx = np.asarray(split_payload["train_idx"], dtype=np.int64)
            val_idx = np.asarray(split_payload["val_idx"], dtype=np.int64)
            test_idx = np.asarray(split_payload["test_idx"], dtype=np.int64)
        elif protocol == "E2_dep":
            leak_ratio = float(cfg.get("leak_ratio", 0.0))
            if sess_list is not None:
                tkeys = [
                    _trial_codes(sess, block_list[s_i] if block_list else None)
                    for s_i, sess in enumerate(sess_list)
                ]
                _off = np.concatenate([[0], np.cumsum([len(s) for s in sess_list])])
                y_list = [y_np[_off[i]:_off[i + 1]] for i in range(len(sess_list))]
            else:
                per_subj = split_cfg.n_sessions * split_cfg.windows_per_session
                wpt = split_cfg.n_windows_per_trial
                tkeys = [np.arange(per_subj) // wpt] * len(ds.paths)
                y_list = [y_np[i * per_subj:(i + 1) * per_subj]
                          for i in range(len(ds.paths))]
            split_payload = make_e2_dep_split(
                tkeys, subject_names=subject_names, seed=seed,
                leak_ratio=leak_ratio, val_ratio=val_ratio, y_list=y_list)
            # v2: val is a fixed trial-level clean set returned by the split;
            # train already contains the contaminated arm.
            train_idx = np.asarray(split_payload["train_idx"], dtype=np.int64)
            contam_idx = np.asarray(split_payload["train_contam_idx"], dtype=np.int64)
            val_idx = np.asarray(split_payload["val_idx"], dtype=np.int64)
            test_idx = np.asarray(split_payload["test_idx"], dtype=np.int64)
            split_payload["leak_ratio_realized_train"] = float(
                len(contam_idx) / max(1, len(train_idx)))
            print(
                f"E2_dep leak_ratio={leak_ratio} "
                f"realized_train={split_payload['leak_ratio_realized_train']:.3f} "
                f"pool={split_payload['contam_pool_windows']}",
                flush=True)
        elif protocol == "P1_trial" and sess_list is not None:
            split_payload = make_p1_trial_holdout(
                sess_list, subject_names=subject_names, seed=seed,
                groups=block_list,
            )
            train_idx = np.asarray(split_payload["train_idx"], dtype=np.int64)
            test_idx = np.asarray(split_payload["test_idx"], dtype=np.int64)
            train_idx, val_idx = _trial_grouped_val(
                train_idx, group_of, val_ratio, seed)
        elif protocol == "window_random_leakage" and sess_list is not None:
            split_payload = make_p1_split_rowrandom(
                sess_list, subject_names=subject_names, seed=seed
            )
            train_idx = np.asarray(split_payload["train_idx"], dtype=np.int64)
            test_idx = np.asarray(split_payload["test_idx"], dtype=np.int64)
            train_idx, val_idx = split_train_val(train_idx, val_ratio, seed)
        elif protocol == "P3_loso" and sess_list is not None:
            # variable-length subjects: bounds from actual per-subject counts
            pos = 0
            bounds = []
            for sess in sess_list:
                bounds.append((pos, pos + len(sess)))
                pos += len(sess)
            si = subject_names.index(args.subject) if args.subject else 0
            test_idx = np.arange(*bounds[si])
            train_pool = np.setdiff1d(np.arange(pos), test_idx)
            train_idx, val_idx = _trial_grouped_val(
                train_pool, group_of, val_ratio, seed)
            # session-aware LOSO must also publish a payload so a shared
            # --split-file can be written (previously stayed None -> a
            # missing canonical file was never produced by P3 jobs)
            split_payload = {
                "protocol": protocol,
                "seed": int(seed),
                "held_out_subject": (
                    args.subject if args.subject else subject_names[si]),
                "subjects": subject_names,
                "n_windows": int(n_windows),
                "train_idx": train_idx.tolist(),
                "val_idx": val_idx.tolist(),
                "test_idx": test_idx.tolist(),
            }
        else:
            train_idx, test_idx = make_split_indices(
                n_subjects=len(ds.paths), cfg=split_cfg, subject_names=subject_names
            )
            per_subj = split_cfg.n_sessions * split_cfg.windows_per_session
            train_idx, val_idx = split_train_val_trial_grouped(
                train_idx,
                val_ratio,
                seed,
                n_subjects=len(ds.paths),
                windows_per_subject=per_subj,
                windows_per_trial=split_cfg.n_windows_per_trial,
            )
            # no-session npz layouts (datasetA P3/P1t) must also publish a
            # payload — the shared --split-file claim below requires one
            # (audit issue B: first writer never produced the canonical
            # file for these folds).
            split_payload = {
                "protocol": protocol,
                "seed": int(seed),
                "held_out_subject": held_out_subject,
                "subjects": subject_names,
                "n_windows": int(n_windows),
                "train_idx": train_idx.tolist(),
                "val_idx": val_idx.tolist(),
                "test_idx": test_idx.tolist(),
            }
    # SYS-09: never silently clip out-of-range indices — a changed sample
    # count means the split/dataset identity changed. Fail fast when a
    # frozen split is in force; only clip for dynamically generated splits
    # where an index can legitimately exceed a filtered dataset (defensive).
    _neg = (train_idx < 0).any() or (test_idx < 0).any() \
        or (val_idx.size and (val_idx < 0).any())
    _oob = (train_idx >= n_windows).any() or (test_idx >= n_windows).any() \
        or (val_idx.size and (val_idx >= n_windows).any())
    if _neg:
        raise SystemExit(
            "split contains NEGATIVE indices — numpy would silently wrap "
            "around; refusing to train")
    if _oob and args.split_file:
        raise SystemExit(
            f"frozen split {args.split_file} references windows outside "
            f"this dataset (n_windows={n_windows}) — dataset identity changed")
    if _oob:
        import warnings
        warnings.warn("split indices exceed n_windows; clipping (non-frozen)")
    train_idx = train_idx[train_idx < n_windows]
    val_idx = val_idx[val_idx < n_windows]
    test_idx = test_idx[test_idx < n_windows]
    _tr, _va, _te = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    _ovl = (_tr & _va) | (_tr & _te) | (_va & _te)
    if _ovl:
        raise SystemExit(
            f"split overlap detected: {len(_ovl)} indices appear in "
            f"multiple partitions (e.g. {sorted(_ovl)[:5]}) — refusing to train")

    # canonical order: all consumers index_select by these arrays, so sort
    # once — file order == used order == hashed order (audit: saved split
    # order hash must match actual order hash)
    train_idx = np.sort(np.asarray(train_idx, dtype=np.int64))
    val_idx = np.sort(np.asarray(val_idx, dtype=np.int64))
    test_idx = np.sort(np.asarray(test_idx, dtype=np.int64))

    # E0 provenance: always persist the FINAL realized indices + content hash
    # (split_sha1_of sorts internally: file order == used order == hashed order)
    split_sha1 = split_sha1_of(train_idx, val_idx, test_idx)
    if split_payload is not None:
        # schema 3 (audit issue A): npz_sig becomes a per-input-view dict —
        # {input_kind: file signature} — accumulating views written by
        # different arms (sta3d torch / channels classical); shared sample
        # identity across views is carried by row_sig instead.
        npz_sig_map = split_payload.get("npz_sig")
        npz_sig_map = dict(npz_sig_map) if isinstance(npz_sig_map, dict) else {}
        npz_sig_map[input_kind] = npz_signature(ds.paths)
        split_payload.update({
            "schema": 3,
            "train_idx": sorted(train_idx.tolist()),
            "val_idx": sorted(val_idx.tolist()),
            "test_idx": sorted(test_idx.tolist()),
            "n_train": int(train_idx.size),
            "n_val": int(val_idx.size),
            "n_test": int(test_idx.size),
            "n_windows": int(n_windows),
            "subjects": subject_names,
            "held_out_session": int(held),
            "row_sig": _row_signature(y_np, subject_names),
            "npz_sig": npz_sig_map,
            "split_sha1": split_sha1,
        })
    if args.write_split_file and split_payload is not None:
        # First-writer claim: publish our realized split, or — if a racer
        # already wrote the canonical file while we were generating ours —
        # adopt the file's indices as authoritative instead of training on
        # a divergent private split. load_validate applies the shared rules
        # to whichever payload comes back (ours included).
        def _validate_claimed(p: dict) -> None:
            _validate_frozen(
                p, n_windows=n_windows, subject_names=subject_names,
                protocol=protocol, npz_sig=npz_signature(ds.paths),
                input_kind=input_kind,
                row_sig=_row_signature(y_np, subject_names),
                seed=seed, held_out_session=held,
                held_out_subject=held_out_subject,
                leak_ratio=(float(cfg.get("leak_ratio", 0.0))
                            if protocol == "E2_dep" else None))

        # issue D: a bad payload must never reach the canonical file —
        # validate ours before the claim so an invalid split raises here
        # rather than publishing (the winner path re-validates anyway).
        _validate_claimed(split_payload)
        Path(args.write_split_file).parent.mkdir(parents=True, exist_ok=True)
        claimed = claim_or_generate_split(
            Path(args.write_split_file), lambda: split_payload,
            load_validate=_validate_claimed)
        _c_tr = np.asarray(claimed["train_idx"], dtype=np.int64)
        _c_va = np.asarray(claimed["val_idx"], dtype=np.int64)
        _c_te = np.asarray(claimed["test_idx"], dtype=np.int64)
        if split_sha1_of(_c_tr, _c_va, _c_te) != split_sha1:
            # Canonical file holds a DIFFERENT split — refold onto it. Guard
            # fold identity first: the same file path must mean the same fold.
            _c_subj = claimed.get("held_out_subject") or claimed.get("subject")
            if _c_subj is not None and args.subject \
                    and str(_c_subj) != str(args.subject):
                raise SystemExit(
                    f"canonical split {args.write_split_file} holds out "
                    f"subject {_c_subj!r} but this job is "
                    f"--subject {args.subject!r} — refusing to adopt a "
                    f"different fold")
            _c_held = claimed.get("held_out_session")
            if _c_held is not None and int(_c_held) != int(held):
                raise SystemExit(
                    f"canonical split {args.write_split_file} holds out "
                    f"session {_c_held} but this job has held={held} — "
                    f"refusing to adopt a different fold")
            train_idx = np.sort(_c_tr)
            val_idx = np.sort(_c_va)
            test_idx = np.sort(_c_te)
            split_payload = claimed
            split_sha1 = split_sha1_of(train_idx, val_idx, test_idx)
            args.split_file = args.write_split_file
            print(
                f"adopted_split={args.write_split_file} sha1={split_sha1} "
                f"(canonical file won the write race)", flush=True)
        elif claimed is split_payload:
            print(
                f"wrote_split={args.write_split_file} sha1={split_sha1}",
                flush=True)
        else:
            # lost the claim but the canonical file holds IDENTICAL indices
            print(
                f"confirmed_split={args.write_split_file} sha1={split_sha1} "
                f"(canonical file already existed)", flush=True)
    if train_idx.size == 0 or test_idx.size == 0 or (protocol == "P2_session" and val_idx.size == 0):
        # Structurally impossible fold, e.g. the subject's only session is the
        # held-out one (ds007554 has uneven sessions per task). Record a skipped
        # result row and exit cleanly so the runner marks the job done.
        reason = (
            "empty_train" if train_idx.size == 0
            else "empty_test" if test_idx.size == 0
            else "empty_val"
        )
        _eeg_only = bool(args.eeg_only or _as_bool((cfg.get("teacher") or {}).get("eeg_only"), False))
        skip_row = {
            "status": "skipped_no_data",
            "reason": reason,
            "protocol": protocol + ("_aware" if sess_list is not None else ""),
            "teacher": teacher_name,
            "eeg_only": _eeg_only,
            "task": cfg["task"],
            "dataset": cfg["dataset"],
            "seed": seed,
            "subjects": subject_names,
            "subject": args.subject,
            "held_out_subject": args.subject if protocol == "P3_loso" else None,
            "held_out_session": int(held),
            "fold": int(held),
            "pair_shuffle": bool(pair_shuffle),
            "pair_shuffle_scope": (
                "trainval_shuffled_test_normal" if (pair_shuffle and two_stage)
                else "train_shuffled_val_test_normal" if pair_shuffle
                else None),
            "label_shuffle": bool(label_shuffle),
            "leak_ratio": float(cfg.get("leak_ratio", 0.0)),
            "n_train": int(train_idx.size),
            "n_val": int(val_idx.size),
            "n_test": int(test_idx.size),
            "code_sig": code_sig,
        }
        _skip_path = Path(args.runs_jsonl)
        _skip_path.parent.mkdir(parents=True, exist_ok=True)
        with _skip_path.open("a", encoding="utf-8") as _f:
            _f.write(json.dumps(skip_row) + "\n")
        print(
            f"SKIP {reason}: n_train={train_idx.size} n_val={val_idx.size} "
            f"n_test={test_idx.size}; wrote skipped row to {_skip_path}", flush=True,
        )
        return
    train_ds = Subset(ds, train_idx.tolist())
    val_ds = Subset(ds, val_idx.tolist()) if val_idx.size else None
    test_ds = Subset(ds, test_idx.tolist())
    batch_size = args.batch_size if args.batch_size is not None else int(cfg.get("batch_size", 32))
    num_workers = args.num_workers if args.num_workers is not None else int(cfg.get("num_workers", 0))
    if os.name == "nt":
        num_workers = 0
    pin_memory = _as_bool(cfg.get("pin_memory"), True) and device.type == "cuda"
    prefetch_factor = int(cfg.get("prefetch_factor", 2))
    use_amp = _as_bool(cfg.get("amp"), True) and device.type == "cuda"

    cache_bytes = int(eeg_np.nbytes + fnirs_np.nbytes)
    bytes_per = cache_bytes / max(n_windows, 1)
    train_bytes = int(bytes_per * len(train_idx))
    val_bytes = int(bytes_per * len(val_idx))
    workspace = 4 * 1024**3
    gpu_cache_mode = "off" if args.no_gpu_cache else args.gpu_cache
    free_b, total_b = (0, 0)
    if device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info()
    # CUR-PERF-01: tiered cache. (a) full fp32 on GPU when everything fits
    # (unchanged numerics for jobs that already fit); (b) train-only fp16 on
    # GPU with val/test pinned — sta3d's compute is ~30ms/step on GPU while a
    # pinned gather is ~10-40x slower, so the train split is what must live
    # device-side; (c) full pinned fallback.
    fit32 = device.type == "cuda" and (train_bytes + val_bytes + workspace) < int(free_b) * 0.92
    fit_tr16 = device.type == "cuda" and (train_bytes // 2 + 2 * 1024**3) < int(free_b) * 0.92
    if gpu_cache_mode == "on":
        cache_dtype = torch.float32
    elif gpu_cache_mode == "auto":
        cache_dtype = torch.float32 if fit32 else (torch.float16 if fit_tr16 else None)
    else:
        cache_dtype = None
    use_gpu_cache = cache_dtype is not None
    # val on GPU only under the full-fp32 tier; tier-b keeps val pinned so a
    # second fp16 job can share the card (eval slices are contiguous, cheap).
    val_place = "cuda" if (use_gpu_cache and cache_dtype == torch.float32) else "pin"

    def _materialize(idx: np.ndarray, place: str):
        idx_t = torch.from_numpy(np.ascontiguousarray(idx, dtype=np.int64))
        eeg_t = torch.from_numpy(eeg_np).index_select(0, idx_t).contiguous()
        fnirs_t = torch.from_numpy(fnirs_np).index_select(0, idx_t).contiguous()
        y_t = torch.from_numpy(y_np).index_select(0, idx_t).contiguous()
        if place == "cuda":
            return (eeg_t.to(device=device, dtype=cache_dtype),
                    fnirs_t.to(device=device, dtype=cache_dtype),
                    y_t.to(device))
        if place == "pin" and pin_memory:
            return eeg_t.pin_memory(), fnirs_t.pin_memory(), y_t.pin_memory()
        return eeg_t, fnirs_t, y_t

    # CUR-PERF-02: sta3d keeps ~22G of per-subject npz arrays alive in
    # ds._cache even though every later consumer uses the concatenated
    # window_arrays / extracted session arrays (the loader path is never
    # touched for sta3d teachers). Drop it so concurrent jobs don't OOM the
    # host RAM; channels jobs keep the (small) cache for __getitem__ probes.
    if spec.input_kind == "sta3d":
        ds._cache = None

    train_eeg = train_fnirs = train_y = None
    val_eeg = val_fnirs = val_y = None
    test_eeg = test_fnirs = test_y = None
    train_loader = val_loader = test_loader = None
    cache_place = "cuda" if use_gpu_cache else "pin"
    try:
        train_eeg, train_fnirs, train_y = _materialize(train_idx, cache_place)
        if val_idx.size:
            val_eeg, val_fnirs, val_y = _materialize(val_idx, val_place if cache_place == "cuda" else "pin")
    except RuntimeError as exc:
        print(f"gpu_cache failed ({exc}); falling back to pinned CPU", flush=True)
        use_gpu_cache = False
        cache_place = "pin"
        torch.cuda.empty_cache()
        train_eeg, train_fnirs, train_y = _materialize(train_idx, cache_place)
        if val_idx.size:
            val_eeg, val_fnirs, val_y = _materialize(val_idx, cache_place)

    # ---- E4: training-time pairing randomization ---------------------------
    # Shuffle whole-trial fNIRS segments across trials within each
    # (subject, session, class) bucket. EEG/labels untouched; test set untouched.
    # v2: equal-length trials only; cyclic derangement => zero fixed points
    # inside swappable groups and no modulo duplication (marginals preserved).
    def _permute_fnirs(fnirs_t: torch.Tensor, flat_ids: np.ndarray):
        rng_ps = np.random.default_rng(seed + 7)
        buckets: dict[tuple, dict[int, list[int]]] = {}
        for pos_i, flat in enumerate(np.asarray(flat_ids).tolist()):
            bk = (int(subj_of[flat]), int(sess_of[flat]), int(y_np[flat]))
            buckets.setdefault(bk, {}).setdefault(int(trial_of[flat]), []).append(pos_i)
        donor = np.arange(len(flat_ids))
        fixed_points = 0          # trials that could not be swapped
        unswappable_groups = 0    # buckets with <2 same-length trials
        n_groups = 0
        swapped_trials = 0
        for trials in buckets.values():
            n_groups += 1
            # group trials by length: only equal-length trials may exchange
            by_len: dict[int, list[list[int]]] = {}
            for t, pos_list in trials.items():
                by_len.setdefault(len(pos_list), []).append(pos_list)
            for pos_lists in by_len.values():
                if len(pos_lists) < 2:
                    fixed_points += len(pos_lists)
                    unswappable_groups += 1
                    continue
                swapped_trials += len(pos_lists)
                order = rng_ps.permutation(len(pos_lists))
                # cyclic shift on a random order => derangement, no repeats
                for j in range(len(pos_lists)):
                    dst_list = pos_lists[int(order[j])]
                    src_list = pos_lists[int(order[(j + 1) % len(pos_lists)])]
                    for k, p in enumerate(dst_list):
                        donor[p] = src_list[k]
        frac = float(np.mean(donor != np.arange(len(flat_ids))))
        stats = {
            "pair_swap_frac": frac,
            "pair_n_groups": n_groups,
            "pair_swapped_trials": swapped_trials,
            "pair_fixed_point_trials": fixed_points,
        }
        if frac > 0:
            fnirs_t = fnirs_t.index_select(
                0, torch.from_numpy(donor).to(fnirs_t.device))
        return fnirs_t, stats

    if pair_shuffle:
        if sess_list is not None:
            _lens = [len(s) for s in sess_list]
            subj_of = np.repeat(np.arange(len(_lens)), _lens)
            sess_of = np.concatenate(sess_list)
            if block_list is not None:
                trial_of = np.concatenate(
                    [_trial_codes(s, b) for s, b in zip(sess_list, block_list)])
            else:
                trial_of = np.concatenate(
                    [np.arange(len(s)) // 10 for s in sess_list])
        else:
            _wps = split_cfg.n_sessions * split_cfg.windows_per_session
            _wpt = split_cfg.n_windows_per_trial
            _ws = split_cfg.windows_per_session
            subj_of = np.arange(n_windows) // _wps
            sess_of = (np.arange(n_windows) % _wps) // _ws
            trial_of = (np.arange(n_windows) % _ws) // _wpt
        train_fnirs, pair_stats = _permute_fnirs(train_fnirs, train_idx)
        swap_frac = pair_stats["pair_swap_frac"]
        print(f"pair_shuffle swap_frac={swap_frac:.3f} "
              f"groups={pair_stats['pair_n_groups']} "
              f"swapped={pair_stats['pair_swapped_trials']} "
              f"fixed={pair_stats['pair_fixed_point_trials']}", flush=True)

    # ---- negative control: permute train labels; val/test keep true labels.
    # A healthy pipeline must fall to ~chance; anything above flags leakage
    # (e.g. features carrying label-correlated identity/session artifacts).
    if label_shuffle:
        rng_ls = np.random.default_rng(seed + 13)
        _perm = rng_ls.permutation(int(train_y.shape[0]))
        train_y = train_y.index_select(
            0, torch.from_numpy(_perm).to(train_y.device))
        print(f"label_shuffle: permuted {int(train_y.shape[0])} train labels "
              f"(val/test untouched)", flush=True)

    print(
        f"data_root={spec.data_root} npz_dir={spec.npz_dir} n_files={len(ds.paths)} "
        f"n_train={len(train_ds)} n_val={len(val_idx)} n_test={len(test_ds)} "
        f"batch_size={batch_size} num_workers=0 "
        f"pin_memory={pin_memory} amp={use_amp} n_windows={n_windows} "
        f"gpu_cache={int(use_gpu_cache)} cache_place={cache_place} "
        f"cache_dtype={cache_dtype} val_place={val_place} "
        f"cache_mb={cache_bytes / 1e6:.1f} train_mb={train_bytes/1e6:.1f} val_mb={val_bytes/1e6:.1f} "
        f"free_mb={free_b/1e6:.0f}/{total_b/1e6:.0f} "
        f"held_out_session={held} eval_test_during_train=0",
        flush=True,
    )

    teacher_kwargs: dict = {"n_classes": n_classes}
    _adj = (cfg.get("teacher") or {}).get("adj_mode")
    if _adj:
        teacher_kwargs["adj_mode"] = str(_adj)
    for _k, _v in (cfg.get("teacher") or {}).items():
        if _k not in {"name", "input_kind", "adj_mode", "eeg_only", "fnirs_only"}:
            teacher_kwargs[_k] = _v
    if _is_channel_teacher(teacher_name) and len(train_ds) > 0:
        probe = train_ds[0]
        teacher_kwargs.update(_channel_kwargs(probe["eeg"], probe["fnirs"]))
        print(f"channel_kwargs={teacher_kwargs}", flush=True)

    eeg_only = args.eeg_only or _as_bool((cfg.get("teacher") or {}).get("eeg_only"), False)
    fnirs_only = args.fnirs_only or _as_bool((cfg.get("teacher") or {}).get("fnirs_only"), False)
    if eeg_only and fnirs_only:
        raise SystemExit("--eeg-only and --fnirs-only are mutually exclusive")

    def _build_model():
        if eeg_only:
            from src.models.teachers.eeg_only import create_eeg_only

            return create_eeg_only(teacher_name, **teacher_kwargs).to(device)
        if fnirs_only:
            from src.models.teachers.fnirs_only import create_fnirs_only

            return create_fnirs_only(teacher_name, **teacher_kwargs).to(device)
        return create_teacher(teacher_name, **teacher_kwargs).to(device)

    model = _build_model()
    run_name = (f"{teacher_name}_eeg" if eeg_only
                else f"{teacher_name}_fnirs" if fnirs_only else teacher_name)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = _grad_scaler(use_amp)
    try:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    except ValueError:
        # LazyModules need one forward pass to materialize params
        if len(train_ds) == 0:
            raise
        s0 = train_ds[0]
        eb = torch.from_numpy(np.asarray(s0["eeg"])).float().unsqueeze(0).to(device)
        fb = torch.from_numpy(np.asarray(s0["fnirs"])).float().unsqueeze(0).to(device)
        with torch.no_grad():
            model.forward_mm(eb, fb)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        # Branches the dummy pass never touched (e.g. the fNIRS stack inside an
        # eeg-only wrapper) stay lazy forever — count only materialized params.
        n_params = sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
            and not isinstance(p, torch.nn.parameter.UninitializedParameter)
        )
    print(f"model={run_name} eeg_only={eeg_only} params={n_params:,} lr={lr} wd={weight_decay}", flush=True)
    # ACCOUNT-01 (issue F): registered params (requires_grad) vs actually-
    # activated — cumulative UNION over all finite train batches, not just
    # the first: a param counts if ANY batch left it a .grad (conditional
    # branches may only fire later). Untouched branches (e.g. the fNIRS
    # stack inside an EEG-only wrapper) keep grad=None -> excluded.
    active_param_ids: set[int] = set()

    def _mark_active_params() -> None:
        active_param_ids.update(
            id(p) for p in model.parameters()
            if p.grad is not None
            and not isinstance(p, torch.nn.parameter.UninitializedParameter))

    ckpt_dir = Path(args.ckpt_dir or cfg.get("ckpt_dir", "logs/ckpts"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # unique per-job identity: seed + held fold + mechanism arms — no ckpt
    # sharing across jobs with different (seed, held, pair_shuffle, leak_ratio)
    _proto_short = {"P2_session": "P2", "P1_trial": "P1t",
                    "window_random_leakage": "P1", "P3_loso": "P3",
                    "E2_dep": "E2"}.get(protocol, protocol)
    tag = (f"{run_name}_{cfg['task']}_{_proto_short}"
           f"_s{seed}_h{held}_{args.subject or ('n'+str(args.max_subjects) if args.max_subjects else 'all')}")
    if pair_shuffle:
        tag += "_pshuf"
    if label_shuffle:
        tag += "_lshuf"
    if protocol == "E2_dep":
        tag += f"_r{int(round(float(cfg.get('leak_ratio', 0.0)) * 100))}"
    ckpt_path = ckpt_dir / f"{tag}.pt"

    def _save(epoch: int, extra: dict | None = None) -> None:
        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "protocol": protocol,
            "teacher": teacher_name,
            "eeg_only": eeg_only,
            "n_params": n_params,
            "lr": lr,
            "seed": seed,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, ckpt_path)

    def _train_epoch(eeg_t, fnirs_t, y_t, loader=None):
        nonlocal nan_skipped_samples
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        if eeg_t is not None:
            n_train = int(y_t.size(0))
            perm = torch.randperm(n_train, device=eeg_t.device)
            need_h2d = eeg_t.device.type != "cuda"
            chunks = [perm[s : s + batch_size]
                      for s in range(0, n_train, batch_size)]
            if len(chunks) > 1 and chunks[-1].numel() == 1:
                # singleton tail breaks BatchNorm — merge INTO the previous
                # chunk (bs+1), no index may appear in two batches.
                chunks[-2] = torch.cat([chunks[-2], chunks[-1]])
                chunks.pop()
            if need_h2d and device.type == "cuda":
                # CUR-PERF-01: index_select on pinned/page-locked source is
                # pathological (~4s per 83MB batch on amax). Gather with np.take
                # into a rotating pair of pinned staging buffers; reuse is gated
                # by each buffer's recorded event, H2D copies stay async.
                eeg_np_t, fn_np_t, y_np_t = eeg_t.numpy(), fnirs_t.numpy(), y_t.numpy()
                max_k = max(int(c.numel()) for c in chunks)
                bufs, buf_np = [], []
                for _bi in range(2):
                    b0 = torch.empty((max_k,) + tuple(eeg_t.shape[1:]), dtype=eeg_t.dtype).pin_memory()
                    b1 = torch.empty((max_k,) + tuple(fnirs_t.shape[1:]), dtype=fnirs_t.dtype).pin_memory()
                    b2 = torch.empty(max_k, dtype=y_t.dtype).pin_memory()
                    bufs.append((b0, b1, b2, torch.cuda.Event()))
                    buf_np.append((b0.numpy(), b1.numpy(), b2.numpy()))
                for bi, sl in enumerate(chunks):
                    k = int(sl.numel())
                    s0, s1, s2 = buf_np[bi % 2]
                    b0, b1, b2, ev = bufs[bi % 2]
                    ev.synchronize()
                    idx_np = sl.numpy()
                    np.take(eeg_np_t, idx_np, axis=0, out=s0[:k])
                    np.take(fn_np_t, idx_np, axis=0, out=s1[:k])
                    np.take(y_np_t, idx_np, axis=0, out=s2[:k])
                    eeg_b = b0[:k].to(device, non_blocking=True)
                    fnirs_b = b1[:k].to(device, non_blocking=True)
                    y_b = b2[:k].to(device, non_blocking=True)
                    ev.record()
                    loss_v, correct, bs = _run_batches(
                        model, opt, scaler, eeg_b, fnirs_b, y_b, use_amp, True, aux_weight,
                    )
                    if not np.isfinite(loss_v):
                        nan_skipped_samples += bs
                        continue
                    _mark_active_params()
                    train_loss += loss_v * bs
                    train_correct += correct
                    train_total += bs
                tr_acc = train_correct / max(1, train_total)
                avg_loss = train_loss / max(1, train_total)
                return avg_loss, tr_acc, train_total
            for sl in chunks:
                eeg_b = eeg_t.index_select(0, sl)
                fnirs_b = fnirs_t.index_select(0, sl)
                y_b = y_t.index_select(0, sl)
                if need_h2d:
                    eeg_b = eeg_b.to(device, non_blocking=True)
                    fnirs_b = fnirs_b.to(device, non_blocking=True)
                    y_b = y_b.to(device, non_blocking=True)
                loss_v, correct, bs = _run_batches(
                    model, opt, scaler, eeg_b, fnirs_b, y_b, use_amp, True, aux_weight,
                )
                if not np.isfinite(loss_v):
                    nan_skipped_samples += bs
                    continue
                _mark_active_params()
                train_loss += loss_v * bs
                train_correct += correct
                train_total += bs
        else:
            for batch in loader:
                eeg = batch["eeg"].to(device, non_blocking=True)
                fnirs = batch["fnirs"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                if int(labels.size(0)) == 1:
                    nan_skipped_samples += 1  # singleton tail: skip, count
                    continue
                loss_v, correct, bs = _run_batches(
                    model, opt, scaler, eeg, fnirs, labels, use_amp, True, aux_weight
                )
                if not np.isfinite(loss_v):
                    nan_skipped_samples += bs
                    continue
                _mark_active_params()
                train_loss += loss_v * bs
                train_correct += correct
                train_total += bs
        tr_acc = train_correct / max(1, train_total)
        avg_loss = train_loss / max(1, train_total)
        return avg_loss, tr_acc, train_total

    def _eval_val():
        if val_y is None:
            raise RuntimeError("P2_v2 requires a validation split")
        return _eval_split(
            model,
            arrays=(val_eeg, val_fnirs, val_y),
            loader=None,
            batch_size=batch_size,
            use_amp=use_amp,
            n_classes=n_classes,
        )

    def _ensure_test_arrays():
        nonlocal test_eeg, test_fnirs, test_y
        if test_eeg is None:
            place = "pin" if pin_memory else "cpu"
            test_eeg, test_fnirs, test_y = _materialize(test_idx, place)
        return test_eeg, test_fnirs, test_y

    def _eval_test(with_preds=False):
        arrays = _ensure_test_arrays()
        return _eval_split(
            model,
            arrays=arrays,
            loader=None,
            batch_size=batch_size,
            use_amp=use_amp,
            n_classes=n_classes,
            want_preds=with_preds,
        )

    adaptive_fnirs_info = {"enabled": False}

    @torch.no_grad()
    def _apply_adaptive_fnirs_gate():
        teacher_cfg = cfg.get("teacher") or {}
        enabled = _as_bool(teacher_cfg.get("adaptive_fnirs_gate"), False)
        adaptive_fnirs_info["enabled"] = bool(enabled)
        if not enabled or eeg_only or not hasattr(model, "fnirs_evidence_scale") or val_eeg is None:
            return
        threshold = float(teacher_cfg.get("adaptive_fnirs_gate_threshold", 0.5))
        fallback = float(teacher_cfg.get("adaptive_fnirs_gate_fallback", 0.0))
        mode = str(teacher_cfg.get("adaptive_fnirs_gate_mode", "evidence_scale"))
        if mode not in {"evidence_scale", "zero_input"}:
            raise ValueError(f"unknown adaptive_fnirs_gate_mode={mode}")
        model.eval()
        preds = []
        n_val = int(val_y.size(0))
        for i0 in range(0, n_val, batch_size):
            eb = val_eeg[i0:i0 + batch_size].to(device, non_blocking=True)
            fb = val_fnirs[i0:i0 + batch_size].to(device, non_blocking=True)
            with _autocast(use_amp):
                out = model.forward_mm(torch.zeros_like(eb), fb)
            preds.append(out.logits.detach().argmax(1).cpu())
        p_np = torch.cat(preds).numpy() if preds else np.zeros(0, dtype=np.int64)
        yv_np = val_y.cpu().numpy()
        fonly = float(macro_f1(p_np, yv_np, n_classes)) if yv_np.size else 0.0
        keep = bool(fonly >= threshold)
        orig = float(model.fnirs_evidence_scale)
        new = orig
        zero_input = False
        if not keep:
            if mode == "evidence_scale":
                new = fallback
                model.fnirs_evidence_scale = new
            else:
                if not hasattr(model, "zero_fnirs_input"):
                    raise ValueError("adaptive zero_input fallback requires model.zero_fnirs_input")
                model.zero_fnirs_input = True
                zero_input = True
        adaptive_fnirs_info.update({
            "val_fnirs_only_macro_f1": fonly,
            "threshold": threshold,
            "fallback": fallback,
            "mode": mode,
            "original_scale": orig,
            "selected_scale": float(new),
            "zero_fnirs_input": zero_input,
            "kept": keep,
        })
        print(
            f"ADAPTIVE_FNIRS_GATE val_fnirs_only_f1={fonly:.4f} threshold={threshold:.4f} "
            f"mode={mode} scale={orig:.4f}->{new:.4f} zero_input={int(zero_input)}",
            flush=True,
        )

    best_val = float("inf")
    best_epoch = 0
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_val_monitor = float("inf") if monitor == "val_loss" else float("-inf")
    bad_epochs = 0
    nan_skipped_samples = 0

    print(f"stage1 start monitor={monitor} checkpoint={monitor}_only test_during_train=0", flush=True)
    for epoch in range(1, epochs + 1):
        t_epoch = time.perf_counter()
        avg_loss, tr_acc, train_total = _train_epoch(train_eeg, train_fnirs, train_y)
        val_loss, val_acc, val_f1 = _eval_val()
        dt = time.perf_counter() - t_epoch
        sps = train_total / max(dt, 1e-6)
        print(
            f"epoch={epoch}/{epochs} loss={avg_loss:.4f} "
            f"train_acc={tr_acc:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} "
            f"val_loss={val_loss:.4f} n_train={train_total} epoch_s={dt:.2f} samples_per_s={sps:.1f}",
            flush=True,
        )
        if monitor == "val_loss":
            metric_now = val_loss
            is_better = metric_now < best_val_monitor - 1e-5
        elif monitor == "val_acc":
            metric_now = val_acc
            is_better = metric_now > best_val_monitor + 1e-6
        elif monitor == "val_f1":
            metric_now = val_f1
            is_better = metric_now > best_val_monitor + 1e-6
        else:
            raise ValueError(f"unknown monitor={monitor}")
        if epoch < min_epochs:
            is_better = False
        if is_better:
            best_val_monitor = metric_now
            best_val = val_loss
            best_epoch = epoch
            best_val_acc = val_acc
            best_val_f1 = val_f1
            bad_epochs = 0
            _save(
                epoch,
                {
                    "best_val_loss": best_val,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "stage": 1,
                },
            )
        else:
            if epoch >= min_epochs:
                bad_epochs += 1
        if patience > 0 and bad_epochs >= patience:
            print(
                f"early_stop epoch={epoch} best_epoch={best_epoch} best_val_loss={best_val:.4f}",
                flush=True,
            )
            break

    print(
        f"done stage1 best_epoch={best_epoch} best_val_loss={best_val:.4f} "
        f"best_val_acc={best_val_acc:.4f} best_val_f1={best_val_f1:.4f} ckpt={ckpt_path}",
        flush=True,
    )

    e_star = int(args.stage2_epochs) if args.stage2_epochs else int(best_epoch)
    e_star = max(e_star, 1)
    test_loss = test_acc = test_f1 = float("nan")
    _yt = _yp = np.zeros(0, dtype=np.int64)
    stage_used = "stage1_best"

    if two_stage:
        seed_everything(seed)
        model = _build_model()
        # ids are per-object: the stage-2 model is what gets tested, so the
        # active-param union must measure IT, not the discarded stage-1 net
        active_param_ids.clear()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scaler = _grad_scaler(use_amp)
        full_idx = np.concatenate([train_idx, val_idx]) if val_idx.size else train_idx
        print(
            f"stage2 start reinit=1 n_train={len(full_idx)} E*={e_star} "
            f"(retrain train+val, test once at end)",
            flush=True,
        )
        # always materialize fresh from disk: stage-1 train_fnirs may already
        # be pair-permuted (E4); concatenating it would double-shuffle
        s2_eeg, s2_fnirs, s2_y = _materialize(full_idx, cache_place)
        if pair_shuffle:
            s2_fnirs, _ = _permute_fnirs(s2_fnirs, full_idx)
        for epoch in range(1, e_star + 1):
            t_epoch = time.perf_counter()
            avg_loss, tr_acc, train_total = _train_epoch(s2_eeg, s2_fnirs, s2_y)
            dt = time.perf_counter() - t_epoch
            print(
                f"stage2={epoch}/{e_star} loss={avg_loss:.4f} train_acc={tr_acc:.4f} "
                f"epoch_s={dt:.2f}",
                flush=True,
            )
        test_loss, test_acc, test_f1, _yt, _yp = _eval_test(with_preds=True)
        _save(e_star, {"stage": 2, "E_star": e_star, "test_acc": test_acc, "test_macro_f1": test_f1})
        stage_used = "stage2_final"
        print(
            f"RESULT stage2_test_acc={test_acc:.4f} stage2_test_f1={test_f1:.4f} "
            f"stage2_test_loss={test_loss:.4f} E*={e_star}",
            flush=True,
        )
    else:
        if args.fixed_epoch_test:
            # no val-based selection of any kind: the in-memory model IS the
            # final-epoch state; never touch the best-val checkpoint file.
            _apply_adaptive_fnirs_gate()
            test_loss, test_acc, test_f1, _yt, _yp = _eval_test(with_preds=True)
            stage_used = "fixed_epoch_final"
        else:
            try:
                blob = torch.load(ckpt_path, map_location=device, weights_only=False)
            except TypeError:
                blob = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(blob["model"])
            _apply_adaptive_fnirs_gate()
            test_loss, test_acc, test_f1, _yt, _yp = _eval_test(with_preds=True)
            stage_used = "stage1_best_then_test"
        print(
            f"RESULT test_acc={test_acc:.4f} test_f1={test_f1:.4f} "
            f"test_loss={test_loss:.4f} (evaluated once after val selection)",
            flush=True,
        )

    # per-fold class-imbalance metrics (test-fold counts, not global share)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for a, b in zip(_yt.tolist(), _yp.tolist()):
        cm[int(a), int(b)] += 1
    _counts = cm.sum(1)
    _rec = [float(cm[c, c] / _counts[c]) if _counts[c] else None
            for c in range(n_classes)]
    class_metrics = {
        "test_class_counts": _counts.tolist(),
        "majority_baseline_acc": float(_counts.max() / max(1, _counts.sum())),
        "balanced_acc": float(np.mean([r for r in _rec if r is not None]))
        if any(r is not None for r in _rec) else None,
        "per_class_recall": _rec,
        "confusion": cm.tolist(),
        "constant_pred": bool(np.unique(_yp).size == 1),
    }

    @torch.no_grad()
    def _probe_eval(mode: str, arrays=None):
        """Audit probe on the trained model over the held-out test set.

        modes: fnirs_zero (mm path, fNIRS blanked) / fnirs_shuffle (batch-permuted
        fNIRS) / fnirs_only (EEG blanked) / eeg_only (dedicated EEG pathway via
        forward_eeg) / gate_off (pin any exposed gate/alpha to 0.5).
        """
        eeg_t, fnirs_t, y_t = arrays if arrays is not None else _ensure_test_arrays()
        model.eval()
        # fixed full-set derangement for fnirs_shuffle: deterministic, no
        # fixed points, independent of batch size/order
        n_test = int(y_t.size(0))
        g = torch.Generator().manual_seed(seed + 7919)
        order = torch.randperm(n_test, generator=g)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(n_test)
        # derangement via conjugated rotation: donor[i]=order[(inv[i]+1)%n],
        # donor[i]==i would require inv[i]+1==inv[i] (impossible)
        donor = order[(inv + 1) % n_test]
        preds = []
        for i0 in range(0, n_test, batch_size):
            eb = eeg_t[i0 : i0 + batch_size].to(device, non_blocking=True)
            fb = fnirs_t[i0 : i0 + batch_size].to(device, non_blocking=True)
            if mode == "fnirs_zero":
                fb = torch.zeros_like(fb)
            elif mode == "fnirs_shuffle":
                fb = fnirs_t[donor[i0 : i0 + batch_size]].to(device, non_blocking=True)
            elif mode == "fnirs_only":
                eb = torch.zeros_like(eb)
            with _autocast(use_amp):
                if mode == "eeg_only" and hasattr(model, "forward_eeg"):
                    o = model.forward_eeg(eb)
                else:
                    o = model.forward_mm(eb, fb)
            preds.append(o.logits.detach().argmax(1).cpu())
        p_np = torch.cat(preds).numpy()
        y_np = y_t.cpu().numpy()
        return float((p_np == y_np).mean()), float(macro_f1(p_np, y_np, n_classes))

    def _audit_probes(arrays=None) -> dict:
        gates = []
        saved = {}
        # pin every exposed gate-like scalar to 0.5 for gate_off probe
        for owner in (model, getattr(model, "core", None)):
            if owner is None:
                continue
            for a in ("alpha", "gate", "g"):
                v = getattr(owner, a, None)
                if torch.is_tensor(v) and v.ndim == 0:
                    gates.append((owner, a, v.item()))
        out = {}
        for mode in ("fnirs_zero", "fnirs_shuffle", "fnirs_only", "eeg_only", "gate_off"):
            if mode == "gate_off" and not gates:
                out[mode] = {"acc": None, "f1": None, "note": "no gate attr"}
                continue
            if mode == "eeg_only" and getattr(model, "eeg_probe_untrained_head", False):
                out[mode] = {"acc": None, "f1": None,
                             "note": "dedicated EEG head not trained under MM objective — score invalid"}
                continue
            try:
                if mode == "gate_off":
                    saved = {id(o): (o, a, getattr(o, a).item()) for o, a, _ in gates}
                    for o, a, _ in gates:
                        getattr(o, a).data.fill_(0.5)
                acc, f1 = _probe_eval(mode, arrays=arrays)
                out[mode] = {"acc": acc, "macro_f1": f1}
            except Exception as e:  # noqa: BLE001 - probe must never crash run
                out[mode] = {"acc": None, "f1": None, "err": str(e)[:200]}
            finally:
                for o, a, val in (saved.values() if mode == "gate_off" else []):
                    getattr(o, a).data.fill_(val)
        return out

    probes = _audit_probes()
    val_probes = _audit_probes(arrays=(val_eeg, val_fnirs, val_y)) if val_eeg is not None else {}
    print(f"AUDIT_PROBES {json.dumps(probes)}", flush=True)

    fusion_stats = {}
    try:
        eeg_t, fnirs_t, y_t = _ensure_test_arrays()
        vals = {k: [] for k in (
            "u_eeg", "u_fnirs", "g_pair", "g_pair_shuffle", "w_eeg", "w_fnirs", "w_syn",
            "evidence_eeg", "evidence_fnirs", "evidence_syn", "evidence_fus")}
        n_test = int(y_t.size(0))
        g = torch.Generator().manual_seed(seed + 7919)
        order = torch.randperm(n_test, generator=g)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(n_test)
        donor_idx = order[(inv + 1) % n_test]
        pis = []
        corrects = []
        model.eval()
        with torch.no_grad():
            for i0 in range(0, int(y_t.size(0)), batch_size):
                eb = eeg_t[i0:i0 + batch_size].to(device, non_blocking=True)
                fb = fnirs_t[i0:i0 + batch_size].to(device, non_blocking=True)
                yb = y_t[i0:i0 + batch_size].to(device, non_blocking=True)
                o = model.forward_mm(eb, fb)
                aux = o.aux or {}
                if not aux:
                    break
                corrects.append((o.logits.argmax(1) == yb).detach().float().cpu())
                for key, akey in (("u_eeg", "u_eeg"), ("u_fnirs", "u_fnirs"),
                                  ("g_pair", "g_pair"), ("w_eeg", "w_eeg"),
                                  ("w_fnirs", "w_fnirs"), ("w_syn", "w_syn")):
                    if akey in aux:
                        vals[key].append(aux[akey].detach().float().reshape(yb.shape[0], -1).mean(1).cpu())
                for key, akey in (("evidence_eeg", "alpha_e"), ("evidence_fnirs", "alpha_f"),
                                  ("evidence_syn", "alpha_s"), ("evidence_fus", "alpha_fus")):
                    if akey in aux:
                        vals[key].append((aux[akey].detach().float().sum(1) - aux[akey].shape[1]).cpu())
                if "pi_lag" in aux:
                    pis.append(aux["pi_lag"].detach().float().cpu())
                if "g_pair" in aux:
                    fbsh = fnirs_t[donor_idx[i0:i0 + batch_size]].to(device, non_blocking=True)
                    osh = model.forward_mm(eb, fbsh)
                    ash = osh.aux or {}
                    if "g_pair" in ash:
                        vals["g_pair_shuffle"].append(ash["g_pair"].detach().float().reshape(yb.shape[0], -1).mean(1).cpu())
        if corrects and vals["u_eeg"]:
            corr = torch.cat(corrects)
            for key in list(vals):
                if vals[key]:
                    v = torch.cat(vals[key])
                    row = {"mean": float(v.mean()), "std": float(v.std(unbiased=False))}
                    pos = corr.bool()
                    if pos.any() and (~pos).any():
                        row["correct_mean"] = float(v[pos].mean())
                        row["error_mean"] = float(v[~pos].mean())
                        row["error_minus_correct"] = float(v[~pos].mean() - v[pos].mean())
                    fusion_stats[key] = row
            if vals.get("g_pair") and vals.get("g_pair_shuffle"):
                fusion_stats["g_pair_normal_minus_shuffle"] = float(torch.cat(vals["g_pair"]).mean() - torch.cat(vals["g_pair_shuffle"]).mean())
            if pis:
                pi = torch.cat(pis)
                ent = -(pi.clamp_min(1e-8) * pi.clamp_min(1e-8).log()).sum(1)
                fusion_stats["pi_lag_mean"] = [float(x) for x in pi.mean(0)]
                fusion_stats["pi_lag_entropy_mean"] = float(ent.mean())
    except Exception as e:  # noqa: BLE001
        fusion_stats = {"error": str(e)[:200]}

    scale_sweep = {}
    if hasattr(model, "fnirs_evidence_scale") and val_eeg is not None:
        orig_scale = float(getattr(model, "fnirs_evidence_scale"))
        try:
            eeg_t, fnirs_t, y_t = _ensure_test_arrays()
            for sv in (0.0, 0.25, 0.5, 1.0):
                model.fnirs_evidence_scale = sv
                va_loss, va_acc, va_f1 = _eval_split(
                    model, arrays=(val_eeg, val_fnirs, val_y), loader=None,
                    batch_size=batch_size, use_amp=use_amp, n_classes=n_classes)
                te_loss, te_acc, te_f1 = _eval_split(
                    model, arrays=(eeg_t, fnirs_t, y_t), loader=None,
                    batch_size=batch_size, use_amp=use_amp, n_classes=n_classes)
                scale_sweep[f"{sv:g}"] = {
                    "val_loss": float(va_loss), "val_acc": float(va_acc), "val_macro_f1": float(va_f1),
                    "test_loss": float(te_loss), "test_acc": float(te_acc), "test_macro_f1": float(te_f1),
                }
        except Exception as e:  # noqa: BLE001
            scale_sweep = {"error": str(e)[:200]}
        finally:
            model.fnirs_evidence_scale = orig_scale

    result = {
        "protocol": protocol + ("_aware" if sess_list is not None else ""),
        "teacher": teacher_name,
        "adj_mode": str((cfg.get("teacher") or {}).get("adj_mode", "gct")),
        "eeg_only": bool(eeg_only),
        "fnirs_only": bool(fnirs_only),
        "task": cfg["task"],
        "dataset": cfg["dataset"],
        "seed": seed,
        "n_subjects": len(ds.paths),
        "subjects": subject_names,
        "held_out_session": int(held),
        "subject": args.subject,
        # P3: held-out subject identity is the fold discriminator (E0 audit)
        "held_out_subject": args.subject if protocol == "P3_loso" else None,
        "fold": int(held),
        "status": "ok",
        "job_tag": tag,
        "pair_shuffle": bool(pair_shuffle),
        "pair_swap_frac": float(swap_frac),
        "pair_n_groups": int(pair_stats.get("pair_n_groups", 0)) if pair_stats else 0,
        "pair_swapped_trials": int(pair_stats.get("pair_swapped_trials", 0)) if pair_stats else 0,
        "pair_fixed_point_trials": int(pair_stats.get("pair_fixed_point_trials", 0)) if pair_stats else 0,
        # accurate naming: random pairing applied to train (and val in stage2
        # retrain); val selection and test are always normally paired
        "pair_shuffle_scope": (
            "trainval_shuffled_test_normal" if (pair_shuffle and two_stage)
            else "train_shuffled_val_test_normal" if pair_shuffle else None),
        "leak_ratio": float(cfg.get("leak_ratio", 0.0)),
        # fraction of final train (post val split) that is same-trial contamination
        "leak_ratio_realized_train": float(
            split_payload.get("leak_ratio_realized_train", 0.0))
        if isinstance(split_payload, dict) else 0.0,
        "leak_ratio_realized": float(split_payload.get("leak_ratio_realized", 0.0))
        if isinstance(split_payload, dict) else 0.0,
        "contam_pool_windows": int(split_payload.get("contam_pool_windows", 0))
        if isinstance(split_payload, dict) else 0,
        "degenerate_subjects": (
            split_payload.get("degenerate_subjects")
            if isinstance(split_payload, dict) else None),
        "stage1_best_epoch": int(best_epoch),
        "monitor": monitor,
        "min_epochs": int(min_epochs),
        "stage1_best_val_loss": float(best_val),
        "stage1_best_val_acc": float(best_val_acc),
        "stage1_best_val_macro_f1": float(best_val_f1),
        "E_star": int(e_star),
        "two_stage": bool(two_stage),
        "stage_used_for_test": stage_used,
        "test_acc": float(test_acc),
        "test_macro_f1": float(test_f1),
        "test_loss": float(test_loss),
        "class_metrics": class_metrics,
        "n_params": int(n_params),
        # params that received a gradient in ANY finite train batch —
        # differs from n_params for wrappers that keep unused branches
        # registered
        "n_params_active": int(sum(
            p.numel() for p in model.parameters()
            if id(p) in active_param_ids)),
        "ckpt": str(ckpt_path),
        "split_file": args.split_file,
        "write_split_file": args.write_split_file,
        "split_sha1": split_sha1,
        "split_n": {"train": int(train_idx.size), "val": int(val_idx.size),
                    "test": int(test_idx.size)},
        "sanity": bool(args.sanity),
        "audit_probes": probes,
        "val_audit_probes": val_probes,
        "test_fusion_stats": fusion_stats,
        "fnirs_scale_sweep": scale_sweep,
        "adaptive_fnirs_gate": adaptive_fnirs_info,
        # audit-contract fields (impl epoch from cfg — recheck bump = 3)
        "impl_version": getattr(model, "name", None)
        or (cfg.get("teacher") or {}).get("name") or "unknown",
        "fidelity": getattr(model, "fidelity", "paper"),
        "skipped_npz": list(getattr(ds, "skipped_npz", []) or []),
        "impl_epoch": int(cfg.get("impl_epoch", 2)),
        "code_sig": code_sig,
        "train_nan_skipped_samples": int(nan_skipped_samples),
        "valid": bool(nan_skipped_samples == 0 and np.isfinite(test_loss)),
        "precision": {
            "amp": bool(use_amp),
            "grad_clip": 1.0,
            "torch": torch.__version__,
        },
    }
    if args.row_tag_json:
        try:
            _extra = json.loads(args.row_tag_json)
            assert isinstance(_extra, dict)
            result.update(_extra)
        except Exception as _e:
            raise SystemExit(f"--row-tag-json invalid JSON: {_e}")
    _fidelity_notes = getattr(model, "fidelity_notes", None)
    if _fidelity_notes is not None:
        result["fidelity_notes"] = _fidelity_notes
    result_path = Path(args.result_json) if args.result_json else ckpt_dir / f"{tag}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    runs_path = Path(args.runs_jsonl)
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    with runs_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print(f"wrote {result_path}; appended {runs_path}", flush=True)
    print(f"done best_epoch={best_epoch} best_val_loss={best_val:.4f} ckpt={ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
