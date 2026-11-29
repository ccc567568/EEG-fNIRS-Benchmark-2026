# Rebuttal patch 6: add caal_v2 differential response to the R2 dose-response paragraph.
# Scientific framing: the null response discriminates mechanisms ONLY IF realized
# contamination parity holds; both readings stated explicitly. Verification pending sync.
import io

P = '/mnt/d/EEG-fNIRS/manuscript/main.tex'
src = io.open(P, encoding='utf-8').read()
edits = []

# ---- D1: extend the R2 paragraph before its final coverage sentence ----
old = ("Coverage remains three recipes on two tasks plus "
       "partial earlier cohorts, so we report the ratio as a mechanism demonstration rather "
       "than a universal constant; the realized-contamination rescaling above applies to both "
       "arms symmetrically.")
new = ("A fourth configuration discriminates the mechanism. CAAL-v2---a channels-input "
       "architecture whose fusion operates on a different representation than the "
       "window-level recipes above---shows a slope difference an order of magnitude smaller "
       "and statistically indistinguishable from zero ($+0.043$ on MA, $+0.024$ on MI, "
       "$p = 0.26$): the same injection that inflates the three window-level fusers by "
       "$+17$ to $+27$pp beyond their EEG arms leaves this architecture essentially "
       "untouched. The contrast is a built-in falsification control for the injection "
       "itself---the corruption is not a universal noise floor that moves every model "
       "equally---and it is consistent with leakage propagating through specific "
       "structural pathways rather than through the data as such. One caveat decides how "
       "strong this reading is: if the realized train-side contamination for CAAL-v2 "
       "matches the window-level cohorts, the immunity is architectural and the "
       "dose--response curve becomes a diagnostic of which fusion structures conduct "
       "leakage; if it does not, the null reflects a failed injection for this input "
       "representation instead. We report the contrast with this caveat attached pending "
       "the realized-contamination breakdown for the extended cohort. Coverage remains "
       "four recipes on two tasks plus partial earlier cohorts, so we report the ratio "
       "as a mechanism demonstration rather than a universal constant; the "
       "realized-contamination rescaling above applies to both arms symmetrically.")
edits.append(('D1', old, new))

applied, failed = [], []
for tag, old, new in edits:
    c = src.count(old)
    if c == 1:
        src = src.replace(old, new)
        applied.append(tag)
    else:
        failed.append((tag, c))
io.open(P, 'w', encoding='utf-8').write(src)
print('applied:', applied, '| failed:', failed)
print('ctrl:', sum(1 for ch in src if ord(ch) < 32 and ch != '\n'))
