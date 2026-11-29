"""NPZ dataloaders with pluggable 3D (sta3d) and channel (channels) views."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

InputKind = Literal["sta3d", "channels"]
DatasetName = Literal["datasetA", "datasetB", "ds007554", "ds007554_v2", "hefmi"]
TaskName = Literal[
    "MI", "MA", "WG", "NBACK", "DSR",
    "DS7_NBACK", "DS7_NBMA", "DS7_FULL", "DS7_MA", "DS7_MI", "DS7_ACT", "DS7_PASS",
    "DS7V2_NBACK", "DS7V2_NBMA", "DS7V2_FULL",
    "HEFMI_N", "HEFMI_P",
]

DS7_DIR = {
    "DS7_NBACK": "NBACK",
    "DS7_NBMA": "NBACKARITHMETIC",
    "DS7_FULL": "FULL",
    "DS7_MA": "MENTALARITHMETIC",
    "DS7_MI": "MOTORIMAGERY",
    "DS7_ACT": "ACTIVEMOTOR",
    "DS7_PASS": "PASSIVEMOTOR",
    "DS7V2_NBACK": "NBACK",
    "DS7V2_NBMA": "NBACKARITHMETIC",
    "DS7V2_FULL": "FULL",
}

HEFMI_DIR = {
    "HEFMI_N": "Normals",
    "HEFMI_P": "Patients",
}


@dataclass(frozen=True)
class DatasetSpec:
    dataset: DatasetName
    task: TaskName
    input_kind: InputKind
    data_root: Path

    @property
    def npz_dir(self) -> Path:
        if self.dataset == "datasetA":
            sub = "model_input_3d" if self.input_kind == "sta3d" else "model_input_no3d"
            return self.data_root / "datasetA" / self.task / sub
        if self.dataset in ("ds007554", "ds007554_v2"):
            # v2 = strict-rest rebuild (rest rows' fNIRS support fully pre-task)
            sub = "model_input_3d" if self.input_kind == "sta3d" else "model_input_no3d"
            return self.data_root / self.dataset / DS7_DIR[self.task] / sub
        if self.dataset == "hefmi":
            # HEFMI-ICH: L/R hand MI, Normals (17 sub) vs ICH Patients (19 sub)
            sub = "model_input_3d" if self.input_kind == "sta3d" else "model_input_no3d"
            return self.data_root / "hefmi" / HEFMI_DIR[self.task] / sub
        sub = "model_input" if self.input_kind == "sta3d" else "model_input_no3d"
        return self.data_root / "datasetB" / self.task / sub

    @property
    def subject_glob(self) -> str:
        return "VP*.npz" if self.dataset == "datasetB" else "S*.npz"


def _one_hot_to_index(label: np.ndarray) -> np.ndarray:
    if label.ndim == 1:
        return label.astype(np.int64)
    if label.shape[-1] > 1:
        return label.argmax(axis=-1).astype(np.int64)
    return label.reshape(-1).astype(np.int64)


def apply_fnirs_scale(
    fnirs: np.ndarray,
    dataset: DatasetName,
    fnirs_scale: float | None = None,
) -> np.ndarray:
    """Per-dataset fNIRS scaling (do not mix A and B without this)."""
    if fnirs_scale is not None:
        return fnirs * fnirs_scale
    if dataset == "datasetB":
        return fnirs * 1e3
    # Dataset A raw HbO/HbR ~1e-5; match STA-Net dynamic range via ×1e6.
    return fnirs * 1e6


def reshape_for_kind(
    eeg: np.ndarray,
    fnirs: np.ndarray,
    input_kind: InputKind,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (eeg, fnirs) arrays ready for model forward."""
    if input_kind == "sta3d":
        # Expected: eeg (N,16,16,600,1), fnirs (N,11,16,16,30,2)
        if eeg.ndim == 5 and eeg.shape[-1] != 1:
            eeg = np.expand_dims(eeg, -1)
        return eeg, fnirs

    # channels view: eeg (N,C,T), fnirs (N,lag,C,T,2)
    if eeg.ndim == 5:
        # sta3d stored but channels requested: take mid spatial slice as fallback
        eeg = eeg[..., 0, :].mean(axis=(1, 2))
    return eeg, fnirs


def student_eeg_view(eeg: np.ndarray, input_kind: InputKind) -> np.ndarray:
    """EEG-only tensor for the shared student (matches teacher EEG geometry)."""
    if input_kind == "sta3d":
        # (N,16,16,600,1) -> (N,1,16,16,600)
        if eeg.ndim == 4:
            eeg = np.expand_dims(eeg, -1)
        return eeg
    # channels: (N,C,T)
    return eeg


def load_npz_sample(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


class EEGfNIRSDataset(Dataset):
    def __init__(
        self,
        spec: DatasetSpec,
        indices: np.ndarray | None = None,
        fnirs_scale: float | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.spec = spec
        self.fnirs_scale = fnirs_scale
        self.dtype = dtype
        paths = sorted(spec.npz_dir.glob(spec.subject_glob))
        if not paths:
            raise FileNotFoundError(f"No npz files under {spec.npz_dir}")
        self.paths = paths
        self._cache: list[dict[str, np.ndarray]] | None = None
        self._index: np.ndarray | None = None
        self.indices = indices

    def _load_all(self) -> list[dict[str, np.ndarray]]:
        if self._cache is not None:
            return self._cache
        samples: list[dict[str, np.ndarray]] = []
        skipped: list[str] = []
        for path in self.paths:
            try:
                raw = load_npz_sample(path)
                eeg, fnirs = reshape_for_kind(raw["eeg"], raw["fnirs"], self.spec.input_kind)
                fnirs = apply_fnirs_scale(fnirs, self.spec.dataset, self.fnirs_scale)
                y = _one_hot_to_index(raw["label"])
            except Exception as exc:  # corrupt/partial npz from interrupted scp
                if getattr(self, "strict_loading", False):
                    raise RuntimeError(
                        f"strict_loading: unreadable npz {path}: "
                        f"{type(exc).__name__} {exc}") from exc
                skipped.append(f"{path.name}: {type(exc).__name__}")
                continue
            n = int(y.shape[0])
            session = raw.get("session")
            if session is None:
                # legacy layout fallback: contiguous thirds are sessions
                session = np.repeat(np.arange(3), n // 3)[:n] if n % 3 == 0 else np.zeros(n)
            samples.append(
                {
                    "eeg": np.ascontiguousarray(eeg, dtype=np.float32),
                    "fnirs": np.ascontiguousarray(fnirs, dtype=np.float32),
                    "label": y,
                    "session": np.asarray(session, dtype=np.int64).reshape(-1),
                    "block": np.asarray(raw.get("block", np.zeros(n)), dtype=np.int64).reshape(-1),
                    "subject": path.stem,
                }
            )
        if skipped:
            # Identity hazard: skipped npz change every downstream index.
            # Record the skip on the instance so the caller can persist it;
            # strict_loading turns this into a hard failure instead.
            print(f"WARNING skipped {len(skipped)} unreadable npz: {skipped}", flush=True)
        self.skipped_npz = skipped
        if not samples:
            raise RuntimeError(f"All {len(self.paths)} npz files failed to load under {self.spec.npz_dir}")
        self.paths = [p for p in self.paths if p.stem in {s["subject"] for s in samples}]
        self._cache = samples
        self._index = None
        return samples

    def _cat_dir(self):
        """Sibling '<npz_dir>_cat' holding pre-concatenated fp32 .npy views."""
        d = Path(self.spec.npz_dir)
        return d.parent / (d.name + "_cat")

    def _cat_manifest(self):
        """Return (doc, dir) when a cat dir exists and its ordered subject
        roster matches self.paths exactly; else None. Falls back to npz."""
        import json as _json
        d = self._cat_dir()
        mf = d / "subjects.json"
        if not mf.is_file():
            return None
        try:
            doc = _json.loads(mf.read_text())
            if doc.get("subjects") != [p.stem for p in self.paths]:
                return None
            if not all((d / f"{k}.npy").is_file() for k in ("eeg", "fnirs", "label")):
                return None
            # Reject if any source npz changed size/mtime since conversion:
            # a silently stale mmap would corrupt split indices vs npz loads.
            for stem, size, mtime in doc.get("files", []):
                st = (self.spec.npz_dir / f"{stem}.npz").stat()
                if st.st_size != size or int(st.st_mtime) != mtime:
                    return None
            return doc, d
        except Exception:
            return None

    def preload(self) -> int:
        """Load subject npz files into RAM once and build an O(1) window index."""
        self._ensure_index()
        assert self._index is not None
        return int(self._index.shape[0])

    def _build_index(self, counts: list[int]) -> None:
        total = int(sum(counts))
        index = np.empty((total, 2), dtype=np.int32)
        pos = 0
        for si, n in enumerate(counts):
            if n <= 0:
                continue
            index[pos : pos + n, 0] = si
            index[pos : pos + n, 1] = np.arange(n, dtype=np.int32)
            pos += n
        self._index = index[:pos]

    def _ensure_index(self) -> None:
        if self._index is not None:
            return
        # CUR-PERF-03: pre-concatenated cat dir -> mmap-backed arrays, no
        # npz preload, no 22G RSS, shared page cache across concurrent jobs.
        cat = self._cat_manifest()
        if cat is not None:
            doc, d = cat
            self._build_index([int(c) for c in doc["counts"]])
            self._mmap_dir = d
            return
        samples = self._load_all()
        if self._index is not None:
            return
        counts = [int(s["label"].shape[0]) for s in samples]
        self._build_index(counts)

    def window_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Concatenate cached subject windows into (eeg, fnirs, label) arrays."""
        self.preload()
        if getattr(self, "_mmap_dir", None) is not None:
            d = self._mmap_dir
            eeg = np.load(d / "eeg.npy", mmap_mode="r")
            fnirs = np.load(d / "fnirs.npy", mmap_mode="r")
            y = np.load(d / "label.npy", mmap_mode="r").astype(np.int64, copy=False)
            return eeg, fnirs, y
        assert self._cache is not None
        eeg = np.concatenate([s["eeg"] for s in self._cache], axis=0)
        fnirs = np.concatenate([s["fnirs"] for s in self._cache], axis=0)
        y = np.concatenate([s["label"] for s in self._cache], axis=0).astype(np.int64, copy=False)
        return eeg, fnirs, y

    def session_arrays(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Per-subject (session, block) arrays aligned to each subject's windows."""
        self.preload()
        if self._cache is None:
            # mmap path left _cache empty; repopulate from npz (slow fallback,
            # only hit when the cat dir lacks a needed aux array).
            self._load_all()
        assert self._cache is not None
        return (
            [s["session"] for s in self._cache],
            [s["block"] for s in self._cache],
        )

    def session_ids_flat(self) -> np.ndarray:
        """Session id per flattened window; ids are per-subject (0..k)."""
        sess_list, _ = self.session_arrays()
        return np.concatenate(sess_list) if sess_list else np.zeros(0, dtype=np.int64)

    def __len__(self) -> int:
        if self.indices is not None:
            return int(len(self.indices))
        self._ensure_index()
        assert self._index is not None
        return int(self._index.shape[0])

    def _flat_index(self, idx: int) -> tuple[int, int]:
        self._ensure_index()
        assert self._index is not None
        if self.indices is not None:
            flat = int(self.indices[idx])
        else:
            flat = int(idx)
        if flat < 0 or flat >= self._index.shape[0]:
            raise IndexError(f"Index {idx} out of range")
        return int(self._index[flat, 0]), int(self._index[flat, 1])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        si, wi = self._flat_index(idx)
        sample = self._load_all()[si]
        eeg = torch.as_tensor(sample["eeg"][wi], dtype=self.dtype)
        fnirs = torch.as_tensor(sample["fnirs"][wi], dtype=self.dtype)
        label = int(sample["label"][wi])
        if self.spec.input_kind == "sta3d":
            student_eeg = eeg
        else:
            student_eeg = torch.as_tensor(
                student_eeg_view(sample["eeg"][wi : wi + 1], self.spec.input_kind)[0],
                dtype=self.dtype,
            )
        return {
            "eeg": eeg,
            "fnirs": fnirs,
            "student_eeg": student_eeg,
            "label": label,
            "subject": sample["subject"],
            "window_idx": wi,
            "session": int(sample["session"][wi]),
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "eeg": torch.stack([b["eeg"] for b in batch]),
        "fnirs": torch.stack([b["fnirs"] for b in batch]),
        "student_eeg": torch.stack([b["student_eeg"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "subject": [b["subject"] for b in batch],
        "window_idx": torch.tensor([b["window_idx"] for b in batch], dtype=torch.long),
        "session": torch.tensor([b["session"] for b in batch], dtype=torch.long),
    }
    return out
