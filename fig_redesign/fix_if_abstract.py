"""Repair main_if.tex abstract: copy the abstract text from main.tex."""
BS = chr(92)

m = open('/mnt/d/EEG-fNIRS/manuscript/main.tex', encoding='utf-8').read()
f = open('/mnt/d/EEG-fNIRS/manuscript/main_if.tex', encoding='utf-8').read()

begin = BS + 'begin{abstract}'
end = BS + 'end{abstract}'

a1 = m.find(begin)
a2 = m.find(end)
assert a1 > 0 and a2 > a1, ('main abstract not found', a1, a2)
mabs = m[a1 + len(begin):a2].strip()
print('main abstract len:', len(mabs))
print('starts with:', mabs[:90])
assert mabs.startswith('Adding a second neural'), 'wrong extraction!'

b1 = f.find(begin)
b2 = f.find(end)
assert b1 > 0 and b2 > b1, ('if abstract not found', b1, b2)
out = f[:b1 + len(begin)] + '\n' + mabs + '\n' + f[b2:]
open('/mnt/d/EEG-fNIRS/manuscript/main_if.tex', 'w', encoding='utf-8').write(out)
print('IF abstract repaired; new file len', len(out))
