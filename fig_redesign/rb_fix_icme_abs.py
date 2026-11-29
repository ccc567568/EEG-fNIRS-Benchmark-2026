# Rewrite the corrupted abstract span in main_icme.tex between fixed anchors
import io

P = '/mnt/d/EEG-fNIRS/manuscript/main_icme.tex'
s = io.open(P, encoding='utf-8').read()

ANCHOR_A = 'Window-mixed evaluation inflates fusion families far beyond their own EEG arms: '
ANCHOR_B = 'Under session-held-out evaluation'

i = s.find(ANCHOR_A)
j = s.find(ANCHOR_B)
assert i != -1 and j != -1 and i < j, (i, j)

replacement = ("on the 202 model$\\times$task cells where both arms are jointly observed, the "
               "median P1$-$P2 gap is $+16.6$ points for fusion against $+3.9$ for the matched "
               "EEG arms, a paired difference-in-gaps of $+7.2$ points (positive in 142/202, "
               "$p{\\approx}7{\\times}10^{-19}$; $+5.5$ after clock-task exclusion). ")
s = s[:i] + ANCHOR_A + replacement + s[j:]
io.open(P, 'w', encoding='utf-8').write(s)

# verify no corruption remains anywhere in file
bad = [(hex(ord(c)), k) for k, c in enumerate(s) if ord(c) < 32 and c != '\n']
print('control chars:', bad)
print('hBc count:', s.count('hBc'))
i2 = s.find('Window-mixed')
print('verify:', repr(s[i2:i2+330]))
