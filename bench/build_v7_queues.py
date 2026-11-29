"""v7 rebuild on czc26: regen matrix, retire pipeline-changed .ok, reshard queues.

Retire rule (must-rerun per audit list):
  - _P1t_ / _P3_        -> val is now real trial-grouped (was window-random)
  - _E2_                -> E2 v2 fixed-set/class-quota redesign
  - P2shuf              -> E4 derangement v2 (equal-length groups, manifest)
  - fnirs_lda_/fnirs_svm_/riem_mdm_le_/csp_lda_  -> all classical rerun
    (SVM convergence acceptance + fixed-label macro-F1 + split schema)
  - tags starting with a v1 model name -> their new matrix simply has no
    v1 jobs; old pending v1 tags get an explicit 'retired' marker so any
    stale queue reference is inert.
Kept (reuse): _P2_ and _P1_ (non-t) rows for unchanged-name models, since
their training path/split semantics are unchanged.
"""
import json, os, re, zlib, subprocess

BENCH = "/cephfs/mnt2/czc26/code/STA-Net/bench"
PY = "/cephfs/mnt2/czc26/miniconda3/envs/czc/bin/python"
STATE = os.path.join(BENCH, "jobs_all.state")

os.chdir("/cephfs/mnt2/czc26/code/STA-Net")

# 1) regen full matrix under v2 model names + impl_epoch.
# DS7_MA/MI/ACT/PASS (event-vs-rest) are structurally non-viable under the
# 22s fNIRS support (audit: ~1:22 rest:event) -> excluded from v7 by design.
TASKS = ("MI,MA,WG,NBACK,DSR,DS7_NBACK,DS7_NBMA,DS7_FULL,"
         "DS7V2_NBACK,DS7V2_NBMA,DS7V2_FULL")
r = subprocess.run(
    [PY, "bench/gen_matrix.py", "--out", "bench/jobs_all_v7.jsonl",
     "--cfg-dir", "bench/cfgs_v7", "--tasks", TASKS],
    capture_output=True, text=True)
print(r.stdout.strip()[-400:]); print(r.stderr.strip()[-400:])
r.check_returncode()

jobs = [json.loads(l) for l in open("bench/jobs_all_v7.jsonl") if l.strip()]
new_tags = {j["tag"] for j in jobs}
print("new matrix:", len(jobs))

# 2) retire stale .ok for pipeline-affected tags still sharing names
RETIRE = re.compile(r"(_P1t_|_P3_|_E2_|P2shuf)")
CLS = ("fnirs_lda_", "fnirs_svm_", "riem_mdm_le_", "csp_lda_")
retired, kept = [], []
for f in os.listdir(STATE):
    if not f.endswith(".ok"):
        continue
    tag = f[:-3]
    if RETIRE.search(tag) or tag.startswith(CLS):
        os.remove(os.path.join(STATE, f))
        retired.append(tag)
    else:
        kept.append(tag)
print(f"retired .ok: {len(retired)}  kept .ok: {len(kept)}")

# 2b) mark pending v1-model tags as retired (they are not in the new matrix
# at all; the marker just makes any stale reference inert + auditable)
V1 = ("sta_net_", "dygfn_", "mstfdn_", "caal_", "deepsync_", "efnet_",
      "tsmmf_", "tsfnet_", "efdfnet_", "eca_fusion_", "dbstfn_",
      "cross_attn_", "eegnet_")
V2T = tuple(m + "v2_" for m in
            ("sta_net_", "dygfn_", "mstfdn_", "caal_", "deepsync_",
             "efnet_", "tsmmf_", "tsfnet_", "efdfnet_", "eca_fusion_",
             "dbstfn_", "cross_attn_", "eegnet_"))
n_v1 = 0
seen = set()
for fn in os.listdir(BENCH):
    if fn.startswith("jobs_gpu") and fn.endswith(".jsonl"):
        for line in open(os.path.join(BENCH, fn)):
            if line.strip():
                try:
                    seen.add(json.loads(line)["tag"])
                except Exception:
                    pass
DEAD_TASK = re.compile(r"_DS7_(MA|MI|ACT|PASS)_")
n_dead = 0
for t in sorted(seen):
    if t in new_tags:
        continue
    if t.startswith(V1) and not t.startswith(V2T):
        open(os.path.join(STATE, f"{t}.ok"), "w").write("retired_impl_v1\n")
        n_v1 += 1
    elif DEAD_TASK.search(t):
        open(os.path.join(STATE, f"{t}.ok"), "w").write(
            "retired_ds7_ev_unsupported\n")
        n_dead += 1
print(f"v1 pending marked retired: {n_v1}; ds7_ev retired: {n_dead}")

# 3) reshard: classical jobs -> jobs_cls.jsonl (CPU runners);
# the rest -> jobs_gpu{0,1,2}.jsonl by crc32%3
fs = [open(f"bench/jobs_gpu{i}.jsonl", "w") for i in range(3)]
fc = open("bench/jobs_cls.jsonl", "w")
cnt = [0, 0, 0]
n_cls = 0
for j in jobs:
    if "run_classical" in j.get("cmd", ""):
        fc.write(json.dumps(j) + "\n")
        n_cls += 1
        continue
    k = zlib.crc32(j["tag"].encode()) % 3
    fs[k].write(json.dumps(j) + "\n")
    cnt[k] += 1
[f.close() for f in fs]
fc.close()
print("queue sizes:", cnt, "cls:", n_cls)

# 4) rerun manifest for the report
with open("bench/rerun_manifest_v7.json", "w") as f:
    json.dump({"new_matrix": "bench/jobs_all_v7.jsonl",
               "n_jobs": len(jobs),
               "retired_ok": retired,
               "kept_ok_count": len(kept),
               "v1_retired": n_v1}, f, indent=1)
print("manifest written")
