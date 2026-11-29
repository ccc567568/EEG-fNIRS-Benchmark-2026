"""Align GPU-hours language across all three manuscript versions."""
from pathlib import Path

P = Path('/mnt/d/EEG-fNIRS/manuscript/main.tex')
src = P.read_text(encoding='utf-8')
a1 = '181{,}236 unique result records ($' + chr(92) + 'approx}$3.9k measured GPU-hours, one GPU per j'
b1 = '181{,}236 unique result records (3{,}439 measured GPU-hours at the instrumented floor, one GPU per j'
if a1 in src:
    src = src.replace(a1, b1, 1)
    print('main abstract aligned')
else:
    print('main abstract anchor MISS')
a2 = 'the reason the matrix consumes $' + chr(92) + 'approx}$3.4k measured GPU-hours'
b2 = 'the reason the matrix consumes more than 3.4k measured GPU-hours'
if a2 in src:
    src = src.replace(a2, b2, 1)
    print('main matrix aligned')
P.write_text(src, encoding='utf-8')

P2 = Path('/mnt/d/EEG-fNIRS/manuscript/main_icme.tex')
s2 = P2.read_text(encoding='utf-8')
c1 = '($' + chr(92) + 'approx}$3.9k measured GPU-hours)'
d1 = '(3{,}439 measured GPU-hours at the instrumented floor)'
if c1 in s2:
    s2 = s2.replace(c1, d1, 1)
    print('icme aligned')
else:
    print('icme anchor MISS')
P2.write_text(s2, encoding='utf-8')

P3 = Path('/mnt/d/EEG-fNIRS/manuscript/main_if.tex')
s3 = P3.read_text(encoding='utf-8')
e1 = 'deduplicated run records ($' + chr(92) + 'approx}$3{,}400 measured GPU-hours)'
f1 = 'run records (3{,}439 measured GPU-hours at the instrumented floor)'
if e1 in s3:
    s3 = s3.replace(e1, f1, 1)
    print('if abstract aligned')
else:
    print('if abstract anchor MISS')
if a2 in s3:
    s3 = s3.replace(a2, b2, 1)
    print('if matrix aligned')
P3.write_text(s3, encoding='utf-8')
