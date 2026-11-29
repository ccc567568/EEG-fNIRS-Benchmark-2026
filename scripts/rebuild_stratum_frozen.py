"""Rebuild analysis/stratum_inventory_frozen.csv from the FROZEN ledger
(data/frozen_final/frozen_admitted.jsonl.gz, 181,236 admitted records).

Schema identical to the legacy stratum_inventory.csv so all downstream figure
scripts can switch input path without logic changes:
  host,epoch,schema,code_sig,dataset,task,protocol,model,modality,rho,
  rows,subjects,seeds,mean_macro_f1,constant_rate
"""
import csv
import gzip
import json
import collections
from pathlib import Path

ROOT = Path(r"D:/EEG-fNIRS") if Path(r"D:/EEG-fNIRS").exists() else Path("/mnt/d/EEG-fNIRS")
IN = ROOT / "data" / "frozen_final" / "frozen_admitted.jsonl.gz"
OUT = ROOT / "analysis" / "stratum_inventory_frozen.csv"

PROTO = {
    'window_random_leakage': 'P1', 'window_random_leakage_aware': 'P1',
    'P1_trial': 'P1t', 'P1_trial_aware': 'P1t',
    'P2_session': 'P2', 'P2_session_aware': 'P2',
    'P3_loso': 'P3', 'P3_loso_aware': 'P3',
    'E2_dep': 'E2', 'E2_dep_aware': 'E2',
}
EEG_MODELS = {'eegnet_v2', 'eegnet_v2w', 'eegnet_v2x', 'eeg_logvar', 'csp_lda', 'riem_mdm_le', 'eegnet', 'conformer'}
FNIRS_MODELS = {'fnirs_conv', 'fnirs_feats', 'fnirs_lda', 'fnirs_svm', 'fnirs_mlp'}


def model_of(r):
    return r.get('teacher') or r.get('model') or '?'


def modality(r):
    m = model_of(r)
    if r.get('eeg_only') is True:
        return 'EEG_arm'
    if m in EEG_MODELS:
        return 'EEG'
    if m in FNIRS_MODELS or m.startswith('fnirs_'):
        return 'fNIRS'
    return 'multimodal'


agg = collections.defaultdict(lambda: {'rows': 0, 'subs': set(), 'seeds': set(), 'f1s': 0.0, 'f1n': 0, 'cnst': 0, 'cn': 0})
n_in = 0
with gzip.open(IN, 'rt', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        n_in += 1
        p = PROTO.get(str(r.get('protocol') or ''))
        if p is None:
            continue
        m = model_of(r)
        t = r.get('task') or '?'
        ds = r.get('dataset') or ''
        cs = r.get('code_sig') or ''
        rho = r.get('leak_ratio') if p == 'E2' else ''
        rho = f'{rho:.1f}' if isinstance(rho, (int, float)) else (rho or '')
        key = (ds, t, p, m, modality(r), rho, cs)
        a = agg[key]
        a['rows'] += 1
        subs = r.get('subjects')
        if isinstance(subs, list):
            for s in subs:
                a['subs'].add(str(s))
        elif r.get('subject'):
            a['subs'].add(str(r['subject']))
        if r.get('seed') is not None:
            a['seeds'].add(str(r['seed']))
        v = r.get('test_macro_f1')
        if isinstance(v, (int, float)):
            a['f1s'] += float(v)
            a['f1n'] += 1
        cm = r.get('class_metrics')
        if isinstance(cm, dict) and 'constant_pred' in cm:
            a['cn'] += 1
            a['cnst'] += 1 if cm['constant_pred'] else 0

lines = []
for (ds, t, p, m, mod, rho, cs), a in agg.items():
    lines.append({
        'host': 'frozen', 'epoch': 'frozen_final', 'schema': 'frozen_ledger',
        'code_sig': cs or 'na', 'dataset': ds, 'task': t, 'protocol': p, 'model': m,
        'modality': mod, 'rho': rho, 'rows': a['rows'],
        'subjects': len(a['subs']), 'seeds': '|'.join(sorted(a['seeds'])),
        'mean_macro_f1': f"{a['f1s'] / a['f1n']:.6f}" if a['f1n'] else '',
        'constant_rate': f"{a['cnst'] / a['cn']:.6f}" if a['cn'] else '',
    })
lines.sort(key=lambda r: (r['dataset'], r['task'], r['protocol'], r['model'], str(r['rho'])))

with open(OUT, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['host', 'epoch', 'schema', 'code_sig', 'dataset', 'task', 'protocol', 'model',
                                      'modality', 'rho', 'rows', 'subjects', 'seeds', 'mean_macro_f1', 'constant_rate'])
    w.writeheader()
    w.writerows(lines)
print('input rows scanned:', n_in)
print('strata written:', len(lines))
print('by modality:', collections.Counter(r['modality'] for r in lines))
print('by protocol:', collections.Counter(r['protocol'] for r in lines))
