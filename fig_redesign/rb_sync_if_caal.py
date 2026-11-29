# Sync main_if.tex with main.tex R2 updates (patch5+patch6) by wholesale paragraph transplant,
# plus add the compressed caal sentence to main_icme.tex.
import io, re

def rd(p): return io.open(p, encoding='utf-8').read()
def wr(p, s): io.open(p, 'w', encoding='utf-8').write(s)

MAIN = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
IF   = '/mnt/d/EEG-fNIRS/manuscript/main_if.tex'
ICME = '/mnt/d/EEG-fNIRS/manuscript/main_icme.tex'

main = rd(MAIN)
tif  = rd(IF)
icme = rd(ICME)
log = []

# ---- 1. transplant the full R2 paragraph main -> IF ----
m_start = main.find('The missing causal control---the same injection applied')
m_end   = main.find('symmetrically.', m_start)
assert m_start > 0 and m_end > m_start, 'main R2 paragraph not found'
m_para = main[m_start:m_end + len('symmetrically.')]

i_start = tif.find('The missing causal control---the same injection applied')
i_end   = tif.find('symmetrically.', i_start)
if i_start > 0 and i_end > i_start:
    tif = tif[:i_start] + m_para + tif[i_end + len('symmetrically.'):]
    log.append('IF: R2 paragraph transplanted (%d chars)' % len(m_para))
else:
    log.append('IF: R2 paragraph NOT FOUND - manual check needed')

# ---- 2. abstract range correction in IF (mirror patch5 C2) ----
c2_old = 'under fixed-test dependency injection the fusion '
if c2_old in tif:
    # find stale ratio phrases in IF abstract and align with main.tex wording
    for stale, fresh in [
        ('6--28 times faster', 'sixfold-to-thirtyfold faster'),
    ]:
        if stale in tif:
            tif = tif.replace(stale, fresh)
            log.append('IF: abstract ratio phrase synced')

# ---- 3. conclusion ratio phrase in IF (mirror patch5 C3) ----
if 'fusion arms inflate 6--28' in tif:
    tif = tif.replace('fusion arms inflate 6--28', 'fusion arms inflate sixfold-to-thirtyfold')
    log.append('IF: conclusion ratio phrase synced')
elif '6--28' in tif:
    # generic fallback: replace any remaining bare range outside math mode
    n_before = tif.count('6--28')
    tif = tif.replace('6--28 times', 'sixfold-to-thirtyfold times')
    log.append('IF: %d residual 6--28 occurrences, ratio-phrase ones synced' % n_before)

# ---- 4. ICME: compressed caal sentence after its E2 dose-response mention ----
anchor_icme = None
for cand in [
    'cross-modal pathway is the conduit',
    'artefacts of the dependency they inject',
]:
    idx = icme.find(cand)
    if idx > 0:
        # insert after the end of that sentence
        sent_end = icme.find('.', idx)
        anchor_icme = sent_end + 1
        break
if anchor_icme:
    caal_sent = (" Notably, the channels-input CAAL-v2 architecture is essentially immune to the "
                 "same injection (slope difference $+0.043$/$+0.024$ on MA/MI, $p = 0.26$), "
                 "indicating that leakage propagates through specific fusion structures rather "
                 "than the data as such.")
    if 'CAAL-v2 architecture is essentially immune' not in icme:
        icme = icme[:anchor_icme] + caal_sent + icme[anchor_icme:]
        log.append('ICME: caal sentence inserted')
    else:
        log.append('ICME: caal sentence already present')
else:
    log.append('ICME: anchor not found - manual check needed')

wr(IF, tif)
wr(ICME, icme)
for l in log: print(l)
for name, s in [('IF', tif), ('ICME', icme)]:
    ctrl = sum(1 for ch in s if ord(ch) < 32 and ch != '\n')
    print('%s ctrl chars: %d' % (name, ctrl))
