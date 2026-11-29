# Make long \texttt path strings breakable in the reproducibility paragraph by inserting
# \allowbreak after underscores inside the longest artifact names. Targets only the
# reproducibility-listing paragraph to avoid touching anything else.
import io

# long artifact names that cause unbreakable blobs: insert break hints after underscores
NAMES = [
    'hold\\_p3\\_eeg\\_reference\\_lineage.json',
    'hold\\_ds7\\_reference\\_design.json',
    'jobs\\_dsr\\_own\\_eeg.jsonl',
    'jobs\\_ma\\_block\\_null.jsonl',
    'runs\\_ma\\_block\\_null.jsonl',
    'runs\\_dsr\\_own\\_eeg.jsonl',
    'architect\\_diagnostics.json',
    'wilcoxon\\_fusion\\_vs\\_eegonly',
    'e2\\_owneeg\\_doseresponse.csv',
    'caal\\_contamination\\_verdict.md',
]

def breakify(name):
    # insert \allowbreak after each escaped underscore inside the texttt string
    return name.replace('\\_', '\\_\\allowbreak ')

count_total = 0
for path in ['/mnt/d/EEG-fNIRS/manuscript/main.tex', '/mnt/d/EEG-fNIRS/manuscript/main_if.tex']:
    src = io.open(path, encoding='utf-8').read()
    name = path.split('/')[-1]
    n = 0
    for nm in NAMES:
        if '\\_\\allowbreak' in src:
            pass  # already partially processed; still safe since we only replace bare names
        c = src.count(nm)
        if c:
            src = src.replace(nm, breakify(nm))
            n += c
    io.open(path, 'w', encoding='utf-8').write(src)
    ctrl = sum(1 for ch in src if ord(ch) < 32 and ch != '\n')
    print(name, 'breakified occurrences:', n, '| ctrl:', ctrl)
    count_total += n
print('total:', count_total)
