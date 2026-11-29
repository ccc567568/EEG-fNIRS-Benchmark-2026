#!/usr/bin/env python3
"""EEG-only Student baseline (no KD). Same P2_session protocol as train_teacher."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset

from src.data.dataset import DatasetSpec, EEGfNIRSDataset
from src.data.paths import resolve_data_root
from src.data.splits import SplitConfig, make_split_indices, split_train_val
from src.models.student_eegnet import STANetEEGStudent, StudentEEGNet


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _as_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _autocast(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        try:
            return torch.amp.autocast("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.autocast(enabled=enabled)


def _grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def collate_student(batch: list[dict]) -> dict:
    return {
        "eeg": torch.stack([b["student_eeg"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
    }


@torch.no_grad()
def _eval_arrays(model, eeg, y, batch_size, use_amp) -> tuple[float, float]:
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    n = int(y.size(0))
    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        with _autocast(use_amp):
            logits, _ = model.forward_eeg(eeg[sl])
            loss = F.cross_entropy(logits, y[sl], reduction="sum")
        loss_sum += float(loss.item())
        correct += int((logits.argmax(1) == y[sl]).sum().item())
        total += int(y[sl].size(0))
    return loss_sum / max(1, total), correct / max(1, total)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/student_stanet.yaml")
    ap.add_argument("--protocol", default="P2_session")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--held-out-session", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    student_cfg = cfg.get("student", {}) or {}
    input_kind = str(student_cfg.get("input_kind", cfg.get("teacher", {}).get("input_kind", "sta3d")))
    epochs = args.epochs if args.epochs is not None else int(cfg.get("epochs", 300))
    protocol = args.protocol or str(cfg.get("protocol", "P2_session"))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    lr = float(args.lr if args.lr is not None else cfg.get("lr", 1e-3))
    patience = int(args.patience if args.patience is not None else cfg.get("patience", 50))
    val_ratio = float(cfg.get("val_ratio", 0.15))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = _as_bool(cfg.get("amp"), True) and device.type == "cuda"

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(
        f"device={device} student=input_kind={input_kind} epochs={epochs} "
        f"protocol={protocol} lr={lr} seed={seed} amp={use_amp}",
        flush=True,
    )

    spec = DatasetSpec(
        dataset=cfg["dataset"],
        task=cfg["task"],
        input_kind=input_kind,
        data_root=resolve_data_root(cfg.get("data_root")),
    )
    ds = EEGfNIRSDataset(spec)
    n_windows = ds.preload()
    subject_names = [p.stem for p in ds.paths]
    split_cfg = SplitConfig(protocol=protocol, seed=seed, val_ratio=val_ratio)  # type: ignore[arg-type]
    if args.held_out_session is not None:
        split_cfg.held_out_session = args.held_out_session
    train_idx, test_idx = make_split_indices(
        n_subjects=len(ds.paths), cfg=split_cfg, subject_names=subject_names
    )
    train_idx = train_idx[train_idx < n_windows]
    test_idx = test_idx[test_idx < n_windows]
    train_idx, val_idx = split_train_val(train_idx, val_ratio, seed=seed)

    batch_size = args.batch_size if args.batch_size is not None else int(cfg.get("batch_size", 64))
    num_workers = int(cfg.get("num_workers", 0))
    if os.name == "nt":
        num_workers = 0

    eeg_np, fnirs_np, y_np = ds.window_arrays()
    # student uses the same student_eeg view as dataset __getitem__
    if input_kind == "sta3d":
        # eeg already (N,16,16,600,1)
        eeg_s = eeg_np
    else:
        eeg_s = eeg_np  # (N,C,T)
    cache_bytes = int(eeg_s.nbytes)
    use_gpu_cache = device.type == "cuda" and cache_bytes <= 12 * 1024**3

    def gather(idx: np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(idx))
        e = torch.from_numpy(eeg_s)
        y = torch.from_numpy(y_np)
        return e.index_select(0, t).to(device), y.index_select(0, t).to(device)

    if use_gpu_cache:
        train_eeg, train_y = gather(train_idx)
        val_eeg, val_y = gather(val_idx) if val_idx.size else (None, None)
        test_eeg, test_y = gather(test_idx)
        train_loader = test_loader = None
    else:
        train_eeg = val_eeg = test_eeg = None
        train_y = val_y = test_y = None
        train_ds = Subset(ds, train_idx.tolist())
        test_ds = Subset(ds, test_idx.tolist())
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
            collate_fn=collate_student, pin_memory=device.type == "cuda",
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
            collate_fn=collate_student, pin_memory=device.type == "cuda",
        )
        val_loader = (
            DataLoader(
                Subset(ds, val_idx.tolist()), batch_size=batch_size, shuffle=False,
                num_workers=num_workers, collate_fn=collate_student,
                pin_memory=device.type == "cuda",
            )
            if val_idx.size
            else None
        )

    print(
        f"data_root={spec.data_root} n_files={len(ds.paths)} n_windows={n_windows} "
        f"n_train={len(train_idx)} n_val={len(val_idx)} n_test={len(test_idx)} "
        f"batch={batch_size} gpu_cache={use_gpu_cache} cache_mb={cache_bytes/1e6:.1f}",
        flush=True,
    )

    student_name = str(student_cfg.get("name", "eegnet"))
    if student_name in ("sta_eeg_only", "sta_eeg", "stanet_eeg"):
        model = STANetEEGStudent(n_classes=int(cfg["n_classes"])).to(device)
    elif input_kind == "sta3d":
        model = StudentEEGNet(input_kind="sta3d", n_classes=int(cfg["n_classes"])).to(device)
    else:
        probe = ds[0]["student_eeg"]
        model = StudentEEGNet(
            input_kind="channels",
            n_classes=int(cfg["n_classes"]),
            n_channels=int(probe.shape[0]),
            n_time=int(probe.shape[-1]),
        ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model={student_name} params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg.get("weight_decay", 0.0)))
    scaler = _grad_scaler(use_amp)

    ckpt_dir = Path(cfg.get("ckpt_dir", "logs/ckpts"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"student_{cfg['dataset']}_{cfg['task']}_{protocol}.pt"

    def save(epoch, tr_acc, te_acc, val_acc, val_loss):
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "train_acc": tr_acc,
                "val_acc": val_acc,
                "test_acc": te_acc,
                "val_loss": val_loss,
                "n_params": n_params,
                "protocol": protocol,
            },
            ckpt_path,
        )

    best_val = float("inf")
    best_epoch = 0
    bad = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = tr_correct = tr_total = 0
        t0 = time.perf_counter()
        if use_gpu_cache:
            n = int(train_y.size(0))
            perm = torch.randperm(n, device=device)
            for s in range(0, n, batch_size):
                sl = perm[s : s + batch_size]
                eeg_b, y_b = train_eeg[sl], train_y[sl]
                opt.zero_grad(set_to_none=True)
                with _autocast(use_amp):
                    logits, _ = model.forward_eeg(eeg_b)
                    loss = F.cross_entropy(logits, y_b)
                if not bool(torch.isfinite(loss.detach()).all()):
                    continue
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                bs = int(y_b.size(0))
                tr_loss += float(loss.item()) * bs
                tr_correct += int((logits.argmax(1) == y_b).sum().item())
                tr_total += bs
        else:
            for batch in train_loader:
                eeg_b = batch["eeg"].to(device, non_blocking=True)
                y_b = batch["label"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with _autocast(use_amp):
                    logits, _ = model.forward_eeg(eeg_b)
                    loss = F.cross_entropy(logits, y_b)
                if not bool(torch.isfinite(loss.detach()).all()):
                    continue
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                bs = int(y_b.size(0))
                tr_loss += float(loss.item()) * bs
                tr_correct += int((logits.argmax(1) == y_b).sum().item())
                tr_total += bs

        if use_gpu_cache:
            te_loss, te_acc = _eval_arrays(model, test_eeg, test_y, batch_size, use_amp)
            if val_eeg is not None:
                val_loss, val_acc = _eval_arrays(model, val_eeg, val_y, batch_size, use_amp)
            else:
                val_loss, val_acc = te_loss, te_acc
        else:
            model.eval()
            te_correct = te_total = 0
            te_loss_sum = 0.0
            with torch.no_grad():
                for batch in test_loader:
                    eeg_b = batch["eeg"].to(device)
                    y_b = batch["label"].to(device)
                    with _autocast(use_amp):
                        logits, _ = model.forward_eeg(eeg_b)
                        loss = F.cross_entropy(logits, y_b, reduction="sum")
                    te_loss_sum += float(loss.item())
                    te_correct += int((logits.argmax(1) == y_b).sum().item())
                    te_total += int(y_b.size(0))
            te_loss = te_loss_sum / max(1, te_total)
            te_acc = te_correct / max(1, te_total)
            if val_idx.size:
                val_loss, val_acc = _eval_arrays(
                    model,
                    torch.from_numpy(eeg_np[val_idx]).to(device),
                    torch.from_numpy(y_np[val_idx]).to(device),
                    batch_size,
                    use_amp,
                )
            else:
                val_loss, val_acc = te_loss, te_acc

        tr_acc = tr_correct / max(1, tr_total)
        dt = time.perf_counter() - t0
        print(
            f"epoch={epoch}/{epochs} loss={tr_loss/max(1,tr_total):.4f} "
            f"train_acc={tr_acc:.4f} val_acc={val_acc:.4f} test_acc={te_acc:.4f} "
            f"val_loss={val_loss:.4f} n_train={tr_total} epoch_s={dt:.2f}",
            flush=True,
        )
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            bad = 0
            save(epoch, tr_acc, te_acc, val_acc, val_loss)
        else:
            bad += 1
        if patience > 0 and bad >= patience:
            print(f"early_stop epoch={epoch} best_epoch={best_epoch} best_val_loss={best_val:.4f}", flush=True)
            break

    print(f"done best_epoch={best_epoch} best_val_loss={best_val:.4f} ckpt={ckpt_path}", flush=True)


if __name__ == "__main__":
    main()

