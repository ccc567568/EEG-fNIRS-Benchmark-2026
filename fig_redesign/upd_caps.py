import sys
p = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = open(p, encoding='utf-8').read()

def swap_cap(src, figfile, newcap):
    i = src.find('\\draftfigure{' + figfile + '}')
    assert i > 0, figfile
    k = src.index('{', src.index('}', i) + 1)
    depth = 0
    end = None
    for x in range(k, len(src)):
        if src[x] == '{':
            depth += 1
        elif src[x] == '}':
            depth -= 1
            if depth == 0:
                end = x
                break
    assert end is not None
    return src[:k+1] + newcap + src[end:]

c23 = ('Fusion $-$ own-EEG-arm paired deltas (pp) as a model$\\times$task significance '
       'matrix, final ledger (85 cells; participant-paired Wilcoxon, $n{=}18$--$29$ per cell). '
       'Blue = fusion ahead, red = fusion behind; bold entries with $*$ carry $p{<}.05$ per cell. '
       'Rows sorted by mean delta; hatched $\\times$ = not observed. The sign structure is '
       'task-organised: MA/WG mostly blue, DSR/NBACK almost uniformly red.\\label{fig:eegarm}')

c09 = ('Multidimensional candidate profiles as a numeric matrix: rows = representative candidates, '
       'columns = protocol-level evidence dimensions (P2, P3, retention P2/P1, gains '
       '$\\Delta$E/$\\Delta$N, E4 sensitivity, non-degenerate rate, coverage). Each cell carries '
       'the observed value; unobserved entries are marked $\\times$ rather than interpolated.\\label{fig:profiles}')

c06 = ('Exploratory means at nominal dependency levels for three tasks (MA, MI, HEFMI\\_P panels), '
       'common participant-seed cohorts; bands = participant bootstrap. Displayed cohorts keep '
       'test-instance identity fixed (hash-verified split triplets); nominal $\\rho$ maps to '
       'realized train contamination at roughly one-half to two-thirds of the dial. The dependency '
       'slope replicates across tasks rather than resting on a single cohort.')

src = swap_cap(src, 'fig23_fusion_vs_eegarm.pdf', c23)
src = swap_cap(src, 'fig09_multidim_profiles.pdf', c09)
src = swap_cap(src, 'fig06_e2_nominal_dependency.pdf', c06)

open(p, 'w', encoding='utf-8').write(src)
print('captions updated ok')
