"""Copy the corrected thebibliography block from main.tex into main_if.tex."""
BS = chr(92)

m = open('/mnt/d/EEG-fNIRS/manuscript/main.tex', encoding='utf-8').read()
f = open('/mnt/d/EEG-fNIRS/manuscript/main_if.tex', encoding='utf-8').read()

begin = BS + 'begin{thebibliography}'
end = BS + 'end{thebibliography}'

ma = m.find(begin)
mb = m.find(end) + len(end)
fa = f.find(begin)
fb = f.find(end) + len(end)
assert ma > 0 and fa > 0 and mb > ma and fb > fa, (ma, mb, fa, fb)

mbib = m[ma:mb]
fbib = f[fa:fb]
print('main bib len', len(mbib), '| if bib len', len(fbib))

# count bibitems in each
print('main bibitems:', mbib.count(BS + 'bibitem'), '| if bibitems:', fbib.count(BS + 'bibitem'))

out = f[:fa] + mbib + f[fb:]
open('/mnt/d/EEG-fNIRS/manuscript/main_if.tex', 'w', encoding='utf-8').write(out)
print('bibliography synced')
