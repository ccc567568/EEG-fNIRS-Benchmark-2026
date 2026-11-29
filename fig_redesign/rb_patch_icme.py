# Fix ICME: repair control-char corruption from earlier heredoc patch + apply I3 body revision
import io

P = '/mnt/d/EEG-fNIRS/manuscript/main_icme.tex'
s = io.open(P, encoding='utf-8').read()

# --- 1. repair control-char corruption in the abstract edit (I1) ---
# TAB+imes -> \times ; BEL+pprox -> \approx
before = s
s = s.replace('\times', 'XIMES')  # guard: no-op safeguard, real replaces below
s = before  # restore; do the real repairs explicitly
s = s.replace('\t' + 'imes', '\\times')
s = s.replace('\x07' + 'pprox', '\\approx')
n_ctrl = sum(1 for ch in s if ord(ch) < 32 and ch != '\n')
print('control chars after repair:', n_ctrl)

# --- 2. verify abstract now reads correctly ---
i = s.find('202 model')
print('abstract segment:', repr(s[i:i+120]))

# --- 3. I3: body M1 replacement ---
old = ("Pairing P1 against P2 within exact strata (same signature, seed grid, held-out subjects, "
       "split hash): across \\textbf{113 multimodal strata} the gap is positive in 101, median "
       "$+25.0$ points (range $-6.2$ to $+67.8$), 51 Bonferroni-significant, none significantly "
       "negative (Fig.~\\ref{fig:inflation}). The identical construction over \\textbf{70 "
       "own-EEG-arm strata} medians only $+5.2$ points (17 significant positive, 1 negative).")
new = ("Pairing P1 against P2 within exact strata, \\emph{restricted to the 202 model$\\times$task "
       "cells in which the fusion arm and its identical-architecture EEG arm are both observed "
       "under both protocols}---the pairing discipline this audit itself imposes---the median gap "
       "is $+16.6$ points for fusion arms against $+3.9$ for the matched EEG arms. The per-cell "
       "difference-in-gaps medians $+7.2$ points (mean $+10.0$; positive in 142/202; Wilcoxon "
       "$p = 6.9{\\times}10^{-19}$), stays at $+5.5$ when the four clock-solvable ds007554 "
       "subtasks are excluded (109/166 positive, $p = 6.8{\\times}10^{-13}$), and survives "
       "regression adjustment for P1 level, task, and dataset covariates "
       "(Fig.~\\ref{fig:inflation}). The unpaired descriptive view is retained in the extended "
       "version of this work; the paired intersection is the valid inference.")
print('I3 old count:', s.count(old))
if s.count(old) == 1:
    s = s.replace(old, new)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('I3 applied, file written')
else:
    # fallback: write anyway since repairs must be saved
    io.open(P, 'w', encoding='utf-8').write(s)
    print('repairs written, I3 still unmatched')
