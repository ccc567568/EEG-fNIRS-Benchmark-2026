# Extract full figure/table inventory from main.tex for the completeness audit.
import io, re

src = io.open('/mnt/d/EEG-fNIRS/manuscript/main.tex', encoding='utf-8').read()

figs = []
for m in re.finditer(re.escape('\\draftfigure{') + r'([^}]+)\}\{(.{0,140})', src, re.S):
    figs.append((src[:m.start()].count('\n') + 1, m.group(1), re.sub(r'\s+', ' ', m.group(2))[:110]))

tabs = []
for m in re.finditer(re.escape('\\caption{') + r'(.{0,110})', src):
    line = src[:m.start()].count('\n') + 1
    ctx = src[max(0, m.start() - 400):m.start()]
    if 'begin{table' in ctx:
        tabs.append((line, re.sub(r'\s+', ' ', m.group(1))[:100]))

inputs = [(src[:m.start()].count('\n') + 1, m.group(1)) for m in re.finditer(re.escape('\\input{') + r'(tab_\w+)\}', src)]

labels = {}
for m in re.finditer(re.escape('\\label{') + r'([^}]+)\}', src):
    labels[m.group(1)] = src[:m.start()].count('\n') + 1

print('=== FIGURES (%d) ===' % len(figs))
for ln, fn, cap in figs:
    print('L%-4d %-42s %s' % (ln, fn, cap))
print()
print('=== TABLE CAPTIONS (%d) ===' % len(tabs))
for ln, cap in tabs:
    print('L%-4d %s' % (ln, cap))
print()
print('=== INPUT TABLES (%d) ===' % len(inputs))
for ln, t in inputs:
    print('L%-4d %s' % (ln, t))
print()
print('total labels:', len(labels))
