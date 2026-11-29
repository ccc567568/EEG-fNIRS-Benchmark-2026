"""Generate the declarative benchmark matrix -> jobs.jsonl

Job granularity: one job = (model, task, protocol, seed, fold) where a fold is
(subject-agnostic session holdout for P1/P2) or (held-out subject for P3).

P2: fold = held_out_session in {0,1,2}, trained jointly over all subjects.
P1: fold = seed (row-random once per seed).
P3: fold = held-out subject (LOSO), only for cross-subject-claiming models.

Every job appends one result line to runs.jsonl (train_teacher does this).
"""
from __future__ import annotations

import argparse
import json
import itertools
from pathlib import Path

MODELS_CORE = [
    "sta_net_v2", "dygfn_v2", "mstfdn_v2", "caal_v2", "asac_net",
    "deepsync_v2", "efnet_v2", "tsmmf_v2", "tsfnet_v2", "efdfnet_v2",
    "eca_fusion_v2", "dbstfn_v2",
    "early_concat", "late_vote", "attn_fusion", "cross_attn_v2",
    "fnirs_conv",
]
MODELS_P3 = [  # cross-subject LOSO coverage (deepsync excluded: ~15min/job)
    "sta_net_v2", "dygfn_v2", "mstfdn_v2", "caal_v2", "asac_net",
    "efnet_v2", "tsmmf_v2", "tsfnet_v2", "efdfnet_v2", "eca_fusion_v2", "dbstfn_v2",
    "early_concat", "late_vote", "attn_fusion", "cross_attn_v2", "fnirs_conv",
]
MODELS_GRID = {"deepsync_v2", "dbstfn_v2", "tsfnet_v2"}  # fixed 16x16 grid tables (28/30ch EEG, 36ch fNIRS only)
NEED_3D = {"sta_net_v2", "dygfn_v2"}  # sta3d inputs; ds007554 has no grid view
# per-model batch overrides: deepsync (152M) OOMs a 24GB card at bs=64
MODEL_BS = {"deepsync_v2": 16}
# models that get a separately-trained EEG-only arm (Delta-MM numerator refs)
MODELS_EEG = [
    "sta_net_v2", "dygfn_v2", "mstfdn_v2", "caal_v2", "asac_net",
    "efnet_v2", "tsmmf_v2", "efdfnet_v2", "eca_fusion_v2",
    "early_concat", "late_vote", "attn_fusion", "cross_attn_v2",
]
TASKS = {
    # task: (dataset, n_classes, n_sessions, n_subjects, subject_fmt)
    "MI": ("datasetA", 2, 3, 29, "S{:02d}"),
    "MA": ("datasetA", 2, 3, 29, "S{:02d}"),
    "WG": ("datasetB", 2, 3, 26, "VP{:03d}"),
    "NBACK": ("datasetB", 3, 3, 26, "VP{:03d}"),
    "DSR": ("datasetB", 2, 3, 26, "VP{:03d}"),
    # ds007554 (BIDS, 32ch EEG / 16ch fNIRS): subject lists = files that exist
    "DS7_NBACK": ("ds007554", 2, 3, 30, "S{:02d}"),
    "DS7_NBMA": ("ds007554", 2, 3, 30, "S{:02d}"),
    "DS7_MA": ("ds007554", 2, 3, 30, "S{:02d}"),
    "DS7_MI": ("ds007554", 2, 3, 30, "S{:02d}"),
    "DS7_FULL": ("ds007554", 2, 3, 30, "S{:02d}"),
    "DS7_ACT": ("ds007554", 2, 3, 30, "S{:02d}"),
    "DS7_PASS": ("ds007554", 2, 3, 30, "S{:02d}"),
    # ds007554_v2 = strict-rest rebuild. Only NB-family tasks keep a real
    # binary design (target vs trigger); MA/MI/ACT/PASS event-vs-rest is not
    # viable under the 22s fNIRS support (~3 clean rest rows/session) and is
    # excluded by design.
    "DS7V2_NBACK": ("ds007554_v2", 2, 3, 30, "S{:02d}"),
    "DS7V2_NBMA": ("ds007554_v2", 2, 3, 30, "S{:02d}"),
    "DS7V2_FULL": ("ds007554_v2", 2, 3, 30, "S{:02d}"),
    # HEFMI-ICH (figshare 28955456): L/R hand MI; 32ch EEG, 90ch fNIRS.
    # Patients S08 excluded at build (single session); per-subject session
    # counts come from hefmi/sessions.json. No 3D/grid view -> no3d only.
    "HEFMI_N": ("hefmi", 2, 3, 17, "S{:02d}"),
    "HEFMI_P": ("hefmi", 2, 3, 20, "S{:02d}"),
}
# ds007554 missing-subject map (no npz => subject absent for that task)
DS7_MISSING = {
    "DS7_ACT": {"S12", "S13", "S14"},
    "DS7_FULL": {"S12", "S13"},
    "DS7_MA": {"S12", "S13"},
    "DS7_NBMA": {"S12", "S13"},
    "DS7_PASS": {"S14", "S15", "S21", "S23", "S27", "S30"},
    "DS7V2_NBACK": set(),
    "DS7V2_NBMA": {"S12", "S13"},
    "DS7V2_FULL": {"S12", "S13"},
    "HEFMI_P": {"S08"},
}
DS7_SESS_JSON = "ds007554/sessions.json"  # relative to data_root
# sessions.json keys are raw BIDS task dirs -> job task names
DS7_DIR_INV = {
    "NBACK": "DS7_NBACK", "NBACKARITHMETIC": "DS7_NBMA", "FULL": "DS7_FULL",
    "MENTALARITHMETIC": "DS7_MA", "MOTORIMAGERY": "DS7_MI",
    "ACTIVEMOTOR": "DS7_ACT", "PASSIVEMOTOR": "DS7_PASS",
}
SEEDS_P2 = [42, 43, 44]
SEEDS_P1 = [42]
SEEDS_P3 = [42]
# E2/E4 mechanism layer (frozen scope): 2 sources x 4 tasks x 4 models x 3 seeds
MODELS_E2E4 = ["early_concat", "late_vote", "sta_net_v2", "cross_attn_v2"]
TASKS_E2E4 = {"MI", "MA", "NBACK", "DSR", "HEFMI_N", "HEFMI_P"}
E2_RATIOS = [0.0, 0.3, 0.7]
SEEDS_E = [42, 43, 44]
# E3 strong-unimodal baselines: torch models join P2/P1/P1t loops for all tasks
# (skipped in P3/EEG-only arms via membership checks); classical methods run as
# CPU-only jobs on the E2/E4 core-task subset.
MODELS_E3_TORCH = ["eegnet_v2", "fnirs_feats", "eeg_logvar"]
# precise names: csp_lda has NO filter bank; riem_mdm_le is log-Euclidean MDM
# ds007554_v2 restricted to the core comparison layer (main-text DS7 rerun)
MODELS_DS7V2 = ["early_concat", "late_vote", "cross_attn_v2",
                "eegnet_v2", "eeg_logvar", "fnirs_feats", "fnirs_conv"]
METHODS_E3_CLS = ["fnirs_lda", "fnirs_svm", "riem_mdm_le", "csp_lda"]

CFG_TEMPLATE = """data_root: {data_root}
dataset: {dataset}
task: {task}
n_classes: {n_classes}
batch_size: {batch_size}
num_workers: 0
pin_memory: true
amp: true
epochs: {epochs}
lr: {lr}
weight_decay: 0.0005
protocol: {protocol}
val_ratio: 0.15
patience: 30
aux_weight: 1.0
seed: {seed}
ckpt_dir: {ckpt_dir}
impl_epoch: 3
teacher:
  name: {model}
  eeg_only: {eeg_only}
"""

# minimal cfg for classical jobs (method carried on CLI)
CLS_CFG = ("data_root: {data_root}\ndataset: {dataset}\ntask: {task}\n"
           "n_classes: {n_classes}\nprotocol: {protocol}\nseed: {seed}\n"
           "val_ratio: 0.15\nimpl_epoch: 3\n")
CLS_CFG_P3 = ("data_root: {data_root}\ndataset: {dataset}\ntask: {task}\n"
              "n_classes: {n_classes}\nprotocol: P3_loso\nseed: {seed}\n"
              "val_ratio: 0.15\nimpl_epoch: 3\n")


PYBIN = "/cephfs/mnt2/czc26/miniconda3/envs/czc/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/jobs.jsonl")
    ap.add_argument("--cfg-dir", default="bench/configs")
    ap.add_argument("--data-root", default="/cephfs/mnt2/czc26/data/STA-Net_processed")
    ap.add_argument("--pybin", default=PYBIN)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--models", default=",".join(MODELS_CORE))
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    models = args.models.split(",") + [m for m in MODELS_E3_TORCH
                                       if m not in args.models.split(",")]
    tasks = {t: TASKS[t] for t in args.tasks.split(",") if t in TASKS}
    # ds007554 session availability: task -> {sub: [sessions]}
    sess_map = {}
    sj = Path(args.data_root) / DS7_SESS_JSON
    if sj.exists():
        sess_map = json.loads(sj.read_text())
        sess_map = {DS7_DIR_INV.get(k, k): v for k, v in sess_map.items()}
        # v2 dataset shares v1 session availability (same recordings)
        for _k, _v in list(sess_map.items()):
            if _k.startswith("DS7_"):
                sess_map.setdefault("DS7V2_" + _k[4:], _v)
    hj = Path(args.data_root) / "hefmi/sessions.json"
    if hj.exists():
        for _k, _v in json.loads(hj.read_text()).items():
            sess_map.setdefault(_k, _v)
    cfg_dir = Path(args.cfg_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    jobs = []

    for (task, (dataset, ncls, nsess, nsub, subfmt)), model in itertools.product(
        sorted(tasks.items()), models):
        if task.startswith("DS7V2_") and model not in MODELS_DS7V2:
            continue  # v2 data = core-comparison layer only
        if (dataset.startswith("ds007554") or dataset == "hefmi") and model in (MODELS_GRID | NEED_3D):
            continue  # grid projection tables don't cover ds007554 channel sets
        missing = DS7_MISSING.get(task, set())
        subs = [subfmt.format(si + 1) for si in range(nsub)
                if subfmt.format(si + 1) not in missing]
        task_sess = sess_map.get(task, {})
        # ---- P2 session-held-out, within-subject: seed x session x subject ----
        for seed, si in itertools.product(SEEDS_P2, range(nsub)):
            sub = subfmt.format(si + 1)
            if sub in missing:
                continue
            sub_sess = task_sess.get(sub, list(range(nsess)))
            if len(sub_sess) < 2:
                continue  # single-session subject can't do session holdout
            for held in sub_sess:
                tag = f"{model}_{task}_P2_s{seed}_h{held}_{si + 1:03d}"
                cfgp = cfg_dir / f"{tag}.yaml"
                cfgp.write_text(CFG_TEMPLATE.format(
                    data_root=args.data_root, dataset=dataset, task=task,
                    n_classes=ncls, epochs=args.epochs, lr=args.lr,
                    protocol="P2_session", seed=seed,
                    ckpt_dir=f"bench/ckpts/{task}", model=model, eeg_only=False,
                    batch_size=MODEL_BS.get(model, 64)))
                jobs.append({
                    "tag": tag, "model": model, "task": task, "dataset": dataset,
                    "protocol": "P2_session", "seed": seed, "fold": held,
                    "held_out_session": held, "subject": sub,
                    "n_classes": ncls,
                    "cmd": (f"{args.pybin} -m src.train.train_teacher --config {cfgp} "
                            f"--subject {sub} --held-out-session {held} "
                            f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_P2_s{seed}_h{held}_{si + 1:03d}.json"),
                    "status": "pending",
                })
        # ---- P1 leaky reference (within-subject random rows): seed x subject ----
        for seed, si in itertools.product(SEEDS_P1, range(nsub)):
            sub = subfmt.format(si + 1)
            if sub in missing:
                continue
            tag = f"{model}_{task}_P1_s{seed}_{si + 1:03d}"
            cfgp = cfg_dir / f"{tag}.yaml"
            cfgp.write_text(CFG_TEMPLATE.format(
                data_root=args.data_root, dataset=dataset, task=task,
                n_classes=ncls, epochs=args.epochs, lr=args.lr,
                protocol="window_random_leakage", seed=seed,
                ckpt_dir=f"bench/ckpts/{task}", model=model, eeg_only=False,
                    batch_size=MODEL_BS.get(model, 64)))
            jobs.append({
                "tag": tag, "model": model, "task": task, "dataset": dataset,
                "protocol": "window_random_leakage", "seed": seed, "fold": 0,
                "subject": sub,
                "cmd": (f"{args.pybin} -m src.train.train_teacher --config {cfgp} "
                        f"--subject {sub} "
                        f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_P1_s{seed}_{si + 1:03d}.json"),
                "status": "pending",
            })
        # ---- P1_trial: block-level holdout (leakage middle rung) ----
        for seed, si in itertools.product(SEEDS_P1, range(nsub)):
            sub = subfmt.format(si + 1)
            if sub in missing:
                continue
            tag = f"{model}_{task}_P1t_s{seed}_{si + 1:03d}"
            cfgp = cfg_dir / f"{tag}.yaml"
            cfgp.write_text(CFG_TEMPLATE.format(
                data_root=args.data_root, dataset=dataset, task=task,
                n_classes=ncls, epochs=args.epochs, lr=args.lr,
                protocol="P1_trial", seed=seed,
                ckpt_dir=f"bench/ckpts/{task}", model=model, eeg_only=False,
                    batch_size=MODEL_BS.get(model, 64)))
            jobs.append({
                "tag": tag, "model": model, "task": task, "dataset": dataset,
                "protocol": "P1_trial", "seed": seed, "fold": 0,
                "subject": sub,
                "cmd": (f"{args.pybin} -m src.train.train_teacher --config {cfgp} "
                        f"--subject {sub} "
                        f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_P1t_s{seed}_{si + 1:03d}.json"),
                "status": "pending",
            })
        # ---- separately-trained EEG-only arms (Delta-MM reference) ----
        if model in MODELS_EEG:
            for seed, si in itertools.product(SEEDS_P2, range(nsub)):
                sub = subfmt.format(si + 1)
                if sub in missing:
                    continue
                sub_sess = task_sess.get(sub, list(range(nsess)))
                if len(sub_sess) < 2:
                    continue
                for held in sub_sess:
                    tag = f"{model}_eeg_{task}_P2_s{seed}_h{held}_{si + 1:03d}"
                    cfgp = cfg_dir / f"{tag}.yaml"
                    cfgp.write_text(CFG_TEMPLATE.format(
                        data_root=args.data_root, dataset=dataset, task=task,
                        n_classes=ncls, epochs=args.epochs, lr=args.lr,
                        protocol="P2_session", seed=seed,
                        ckpt_dir=f"bench/ckpts/{task}", model=model, eeg_only=True,
                        batch_size=MODEL_BS.get(model, 64)))
                    jobs.append({
                        "tag": tag, "model": model, "task": task,
                        "dataset": dataset, "protocol": "P2_session",
                        "seed": seed, "fold": held, "held_out_session": held,
                        "subject": sub, "n_classes": ncls, "eeg_only": True,
                        "cmd": (f"{args.pybin} -m src.train.train_teacher --config {cfgp} "
                                f"--subject {sub} --held-out-session {held} "
                                f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_P2_s{seed}_h{held}_{si + 1:03d}.json"),
                        "status": "pending",
                    })
            for seed, si in itertools.product(SEEDS_P1, range(nsub)):
                sub = subfmt.format(si + 1)
                if sub in missing:
                    continue
                tag = f"{model}_eeg_{task}_P1_s{seed}_{si + 1:03d}"
                cfgp = cfg_dir / f"{tag}.yaml"
                cfgp.write_text(CFG_TEMPLATE.format(
                    data_root=args.data_root, dataset=dataset, task=task,
                    n_classes=ncls, epochs=args.epochs, lr=args.lr,
                    protocol="window_random_leakage", seed=seed,
                    ckpt_dir=f"bench/ckpts/{task}", model=model, eeg_only=True,
                        batch_size=MODEL_BS.get(model, 64)))
                jobs.append({
                    "tag": tag, "model": model, "task": task, "dataset": dataset,
                    "protocol": "window_random_leakage", "seed": seed, "fold": 0,
                    "subject": sub, "eeg_only": True,
                    "cmd": (f"{args.pybin} -m src.train.train_teacher --config {cfgp} "
                            f"--subject {sub} "
                            f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_P1_s{seed}_{si + 1:03d}.json"),
                    "status": "pending",
                })
    # ---- P3 LOSO ----
    for task, (dataset, ncls, nsess, nsub, subfmt) in sorted(tasks.items()):
        missing = DS7_MISSING.get(task, set())
        p3_models = list(MODELS_P3)
        if task in TASKS_E2E4:
            p3_models += [m for m in MODELS_E3_TORCH if m not in p3_models]
        for model in p3_models:
            if model not in models:
                continue
            if (dataset.startswith("ds007554") or dataset == "hefmi") and model in (MODELS_GRID | NEED_3D):
                continue
            for seed in SEEDS_P3:
                for si in range(nsub):
                    sub = subfmt.format(si + 1)
                    if sub in missing:
                        continue
                    tag = f"{model}_{task}_P3_s{seed}_sub{si:02d}"
                    cfgp = cfg_dir / f"{tag}.yaml"
                    cfgp.write_text(CFG_TEMPLATE.format(
                        data_root=args.data_root, dataset=dataset, task=task,
                        n_classes=ncls, epochs=args.epochs, lr=args.lr,
                        protocol="P3_loso", seed=seed,
                        ckpt_dir=f"bench/ckpts/{task}", model=model, eeg_only=False,
                    batch_size=MODEL_BS.get(model, 64)))
                    jobs.append({
                        "tag": tag, "model": model, "task": task,
                        "dataset": dataset, "protocol": "P3_loso", "seed": seed,
                        "fold": si, "subject": sub,
                        "cmd": (f"{args.pybin} -m src.train.train_teacher --config {cfgp} "
                                f"--subject {sub} "
                                f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_P3_s{seed}_{sub}.json"),
                        "status": "pending",
                    })
        # P3 for classical methods on core tasks (CPU jobs)
        if task in TASKS_E2E4:
            for method in METHODS_E3_CLS:
                for seed in SEEDS_P3:
                    for si in range(nsub):
                        sub = subfmt.format(si + 1)
                        if sub in missing:
                            continue
                        tag = f"{method}_{task}_P3_s{seed}_{sub}_e3"
                        cfgp = cfg_dir / f"{tag}.yaml"
                        cfgp.write_text(CLS_CFG_P3.format(
                            data_root=args.data_root, dataset=dataset,
                            task=task, n_classes=ncls, seed=seed))
                        jobs.append({
                            "tag": tag, "model": method, "task": task,
                            "dataset": dataset, "protocol": "P3_loso",
                            "seed": seed, "fold": si, "subject": sub,
                            "n_classes": ncls, "kind": "classical",
                            "cmd": (f"{args.pybin} bench/run_classical.py "
                                    f"--config {cfgp} --subject {sub} "
                                    f"--method {method} --impl-epoch 3 --tag {tag} "
                                    f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_P3_s{seed}_{sub}.json"),
                            "status": "pending",
                        })

    # ---- E2: controlled same-trial dependency (leak_ratio sweep) ----
    for task in sorted(TASKS_E2E4 & set(tasks)):
        dataset, ncls, nsess, nsub, subfmt = TASKS[task]
        missing = DS7_MISSING.get(task, set())
        for model in MODELS_E2E4:
            if model not in models:
                continue
            if dataset == "hefmi" and model in (MODELS_GRID | NEED_3D):
                continue
            for seed, rho, si in itertools.product(
                    SEEDS_E, E2_RATIOS, range(nsub)):
                sub = subfmt.format(si + 1)
                if sub in missing:
                    continue
                tag = f"{model}_{task}_E2_r{int(rho * 100)}_s{seed}_{si + 1:03d}"
                cfgp = cfg_dir / f"{tag}.yaml"
                cfgp.write_text(CFG_TEMPLATE.format(
                    data_root=args.data_root, dataset=dataset, task=task,
                    n_classes=ncls, epochs=args.epochs, lr=args.lr,
                    protocol="E2_dep", seed=seed,
                    ckpt_dir=f"bench/ckpts/{task}", model=model, eeg_only=False,
                    batch_size=MODEL_BS.get(model, 64)) + f"leak_ratio: {rho}\n")
                jobs.append({
                    "tag": tag, "model": model, "task": task,
                    "dataset": dataset, "protocol": "E2_dep", "seed": seed,
                    "fold": 0, "subject": sub, "n_classes": ncls,
                    "leak_ratio": rho,
                    "cmd": (f"{args.pybin} -m src.train.train_teacher --config {cfgp} "
                            f"--subject {sub} "
                            f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_E2_r{int(rho * 100)}_s{seed}_{si + 1:03d}.json"),
                    "status": "pending",
                })
    # ---- E4: pairing randomization (P2 splits/seeds + pair_shuffle arm) ----
    for task in sorted(TASKS_E2E4 & set(tasks)):
        dataset, ncls, nsess, nsub, subfmt = TASKS[task]
        task_sess = sess_map.get(task, {})
        missing = DS7_MISSING.get(task, set())
        for model in MODELS_E2E4:
            if model not in models:
                continue
            if dataset == "hefmi" and model in (MODELS_GRID | NEED_3D):
                continue
            for seed, si in itertools.product(SEEDS_E, range(nsub)):
                sub = subfmt.format(si + 1)
                if sub in missing:
                    continue
                sub_sess = task_sess.get(sub, list(range(nsess)))
                if len(sub_sess) < 2:
                    continue
                for held in sub_sess:
                    tag = f"{model}_{task}_P2shuf_s{seed}_h{held}_{si + 1:03d}"
                    cfgp = cfg_dir / f"{tag}.yaml"
                    cfgp.write_text(CFG_TEMPLATE.format(
                        data_root=args.data_root, dataset=dataset, task=task,
                        n_classes=ncls, epochs=args.epochs, lr=args.lr,
                        protocol="P2_session", seed=seed,
                        ckpt_dir=f"bench/ckpts/{task}", model=model, eeg_only=False,
                        batch_size=MODEL_BS.get(model, 64)) + "pair_shuffle: true\n")
                    jobs.append({
                        "tag": tag, "model": model, "task": task,
                        "dataset": dataset, "protocol": "P2_session",
                        "seed": seed, "fold": held, "held_out_session": held,
                        "subject": sub, "n_classes": ncls,
                        "pair_shuffle": True,
                        "cmd": (f"{args.pybin} -m src.train.train_teacher --config {cfgp} "
                                f"--subject {sub} --held-out-session {held} "
                                f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_P2_s{seed}_h{held}_{si + 1:03d}.json"),
                        "status": "pending",
                    })

    # ---- E3 classical baselines (CPU): same frozen splits, sklearn-style ----
    for task in sorted(TASKS_E2E4 & set(tasks)):
        dataset, ncls, nsess, nsub, subfmt = TASKS[task]
        task_sess = sess_map.get(task, {})
        missing = DS7_MISSING.get(task, set())
        for method in METHODS_E3_CLS:
            for seed, si in itertools.product(SEEDS_E, range(nsub)):
                sub = subfmt.format(si + 1)
                if sub in missing:
                    continue
                sub_sess = task_sess.get(sub, list(range(nsess)))
                if len(sub_sess) < 2:
                    continue
                for held in sub_sess:
                    tag = f"{method}_{task}_P2_s{seed}_h{held}_{si + 1:03d}_e3"
                    cfgp = cfg_dir / f"{tag}.yaml"
                    cfgp.write_text(CLS_CFG.format(
                        data_root=args.data_root, dataset=dataset, task=task,
                        n_classes=ncls, protocol="P2_session", seed=seed))
                    jobs.append({
                        "tag": tag, "model": method, "task": task,
                        "dataset": dataset, "protocol": "P2_session",
                        "seed": seed, "fold": held, "held_out_session": held,
                        "subject": sub, "n_classes": ncls, "kind": "classical",
                        "cmd": (f"{args.pybin} bench/run_classical.py "
                                f"--config {cfgp} --subject {sub} "
                                f"--held-out-session {held} --method {method} --impl-epoch 3 --tag {tag} "
                                f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_P2_s{seed}_h{held}_{si + 1:03d}.json"),
                        "status": "pending",
                    })
            for proto, pname in (("window_random_leakage", "P1"),
                                 ("P1_trial", "P1t")):
                for si in range(nsub):
                    sub = subfmt.format(si + 1)
                    if sub in missing:
                        continue
                    seed = SEEDS_E[0]
                    tag = f"{method}_{task}_{pname}_s{seed}_{si + 1:03d}_e3"
                    cfgp = cfg_dir / f"{tag}.yaml"
                    cfgp.write_text(CLS_CFG.format(
                        data_root=args.data_root, dataset=dataset, task=task,
                        n_classes=ncls, protocol=proto, seed=seed))
                    jobs.append({
                        "tag": tag, "model": method, "task": task,
                        "dataset": dataset, "protocol": proto, "seed": seed,
                        "fold": 0, "subject": sub, "n_classes": ncls,
                        "kind": "classical",
                        "cmd": (f"{args.pybin} bench/run_classical.py "
                                f"--config {cfgp} --subject {sub} "
                                f"--method {method} --impl-epoch 3 --tag {tag} "
                                f"--runs-jsonl bench/runs.jsonl "
                            f"--split-file bench/splits/{task}_{pname}_s{seed}_{si + 1:03d}.json"),
                        "status": "pending",
                    })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    n_p2 = sum(1 for j in jobs if j["protocol"] == "P2_session")
    n_p1 = sum(1 for j in jobs if j["protocol"] == "window_random_leakage")
    n_p3 = sum(1 for j in jobs if j["protocol"] == "P3_loso")
    n_e2 = sum(1 for j in jobs if j["protocol"] == "E2_dep")
    n_e4 = sum(1 for j in jobs if j.get("pair_shuffle"))
    n_cls = sum(1 for j in jobs if j.get("kind") == "classical")
    print(f"jobs={len(jobs)} (P2={n_p2} P1={n_p1} P3={n_p3} "
          f"E2={n_e2} E4={n_e4} cls={n_cls}) -> {out}")


if __name__ == "__main__":
    main()
