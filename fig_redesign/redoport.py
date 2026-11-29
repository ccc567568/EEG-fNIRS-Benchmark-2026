"""Restore IF from backup and redo the full port sequence correctly.

All backslash-sensitive matching uses chr(92) to avoid escape mangling.
"""
import shutil

BS = chr(92)
MS = '/mnt/d/EEG-fNIRS/manuscript/'

# 1. restore backup (has fig23 caption fix, pre-port)
shutil.copy(MS + 'main_if_preport_backup.tex', MS + 'main_if.tex')
print('restored backup')

# 2. narrative port: copy Introduction..Conclusion span from main.tex
m = open(MS + 'main.tex', encoding='utf-8').read()
f = open(MS + 'main_if.tex', encoding='utf-8').read()

sec = BS + 'section{Introduction}'
apx = BS + 'section{Per-candidate protocol profiles}'

ma, mb = m.find(sec), m.find(apx)
fa, fb = f.find(sec), f.find(apx)
assert min(ma, mb, fa, fb) > 0, (ma, mb, fa, fb)
out = f[:fa] + m[ma:mb] + f[fb:]
open(MS + 'main_if.tex', 'w', encoding='utf-8').write(out)
print('ported narrative:', mb - ma, 'chars')
