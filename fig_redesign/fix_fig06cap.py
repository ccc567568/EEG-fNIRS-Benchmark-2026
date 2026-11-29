p = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = open(p, encoding='utf-8').read()

old = ('Exploratory means at nominal dependency levels for three tasks (MA, MI, HEFMI\\_P panels), '
       'common participant-seed cohorts; bands = participant bootstrap. Displayed cohorts keep '
       'test-instance identity fixed (hash-verified split triplets); nominal $\\rho$ maps to '
       'realized train contamination at roughly one-half to two-thirds of the dial. The dependency '
       'slope replicates across tasks rather than resting on a single cohort.')

new = ('Exploratory means at nominal dependency levels, one slope per task (MA, MI, HEFMI\\_P), '
       'common participant-seed cohorts; bands = $\\pm 1.96$ s.e. across participants. Displayed '
       'cohorts keep test-instance identity fixed (hash-verified split triplets). The grey row under '
       'the axis gives realized train contamination after the hash-verified split audit---roughly '
       'one-half to two-thirds of the nominal dial. The inflation slope replicates across three '
       'independent tasks rather than resting on a single cohort.')

print('anchor present:', old in src)
if old in src:
    src = src.replace(old, new)
    open(p, 'w', encoding='utf-8', newline='\n').write(src)
    chk = open(p, encoding='utf-8').read()
    print('verify:', 'one slope per task' in chk)
