# Repair + rewrite the corrupted R2 sentence span in main_icme.tex
import io

P = '/mnt/d/EEG-fNIRS/manuscript/main_icme.tex'
s = io.open(P, encoding='utf-8').read()

START = "The causal control the design requires now exists:"
END = "\\subsection{Fusion gains are task- and reference-dependent}"

i = s.find(START)
j = s.find(END)
assert i != -1 and j != -1 and i < j, (i, j)

clean = ("The causal control the design requires now exists: running "
         "the same injection through the identical architecture's EEG-only arm on per-case "
         "hash-identical test instances (1{,}566 verified case pairs), the fusion arm responds "
         "6--28$\\times$ faster than its EEG arm (MA: AttnFusion $+22.2$pp vs $+2.0$pp; MI: "
         "CrossAttn-v2 $+25.2$pp vs $+0.9$pp)---the cross-modal pathway is the leakage conduit, "
         "and the clean-baseline fusion advantage is small (MA: 0.733 vs 0.706 at $\\rho{=}0$)."
         "\n\n")

s = s[:i] + clean + s[j:]
io.open(P, 'w', encoding='utf-8').write(s)
bad = sum(1 for ch in s if ord(ch) < 32 and ch != '\n')
print('ctrl:', bad)
k = s.find('The causal control')
print('verify:', repr(s[k:k+200]))
