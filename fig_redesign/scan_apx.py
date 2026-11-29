"""Compare appendix spans of main.tex and main_if.tex; scan for stale markers."""
BS = chr(92)

def apx_of(path):
    src = open(path, encoding='utf-8').read()
    c = src.find(BS + 'section{Per-candidate protocol profiles}')
    d = src.find(BS + 'end{document}')
    return src[c:d]

ma = apx_of('/mnt/d/EEG-fNIRS/manuscript/main.tex')
fa = apx_of('/mnt/d/EEG-fNIRS/manuscript/main_if.tex')
print('main apx len', len(ma), '| if apx len', len(fa))
print('identical:', ma == fa)

if ma != fa:
    # first difference
    n = min(len(ma), len(fa))
    i = 0
    while i < n and ma[i] == fa[i]:
        i += 1
    print('first diff at', i)
    print('main:', repr(ma[max(0, i - 60):i + 120]))
    print('if  :', repr(fa[max(0, i - 60):i + 120]))

for pat in ['222{,}435', '85-cell', '85 cells', '59-stratum', '1 of 40', 'measurable in advance',
            'staged', 'Working draft', 'subsequently completed', 'rho=0.66', 'snapshot']:
    for tag, txt in (('main', ma), ('if', fa)):
        cnt = txt.count(pat)
        if cnt:
            print(tag, 'appendix:', repr(pat), 'x', cnt)
