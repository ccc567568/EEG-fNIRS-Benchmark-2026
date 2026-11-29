"""Remove stale fig03 block and unrun capacity-sweep sentence from main.tex."""
p = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = open(p, encoding='utf-8').read()

start = src.find('\\draftfigure{fig03_p2_own_eeg_gains.pdf}')
endmark = '\\label{fig:owneeg59}}'
end = src.find(endmark) + len(endmark)
assert 0 < start < end, (start, end)
print('removing fig03 block of', end - start, 'chars')
src = src[:start] + src[end:]

a = (' A causal counterpart to this observational read---a same-architecture '
     'capacity sweep (four width tiers across five fusion families, plus two '
     'paper-inspired modules, $' + chr(92) + 'sim}$25k jobs generated)---is '
     'staged but has not yet run.')
if a in src:
    src = src.replace(a, '', 1)
    print('staged sentence removed')
else:
    print('staged anchor MISS')

open(p, 'w', encoding='utf-8').write(src)
print('written')
