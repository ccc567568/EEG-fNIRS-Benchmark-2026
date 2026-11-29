# Rebuttal patch 8: Q5 fidelity table + corrected claim-matching text.
# Fixes the task-diluted composition error in the existing fig:claims discussion and
# inserts a per-task fidelity table with honest disclosure of the window-schema caveat.
import io

FILES = ['/mnt/d/EEG-fNIRS/manuscript/main.tex', '/mnt/d/EEG-fNIRS/manuscript/main_if.tex']

# ---- F1: correct the task-diluted sentence in the fig:claims paragraph ----
old_tail = ("Figure~\\ref{fig:claims} places the same effect against the literature: for the "
            "fourteen surveyed methods with reproduced counterparts, the paper-reported headline "
            "number exceeds our same-tier measurement by up to 51.8 points (MSTFDN "
            "$97.0\\%\\to45.3\\%$; TAFN $98.0\\%\\to51.1\\%$), while even the two papers whose "
            "protocol we could match most closely now sit 14.9--18.5 points above our same-tier "
            "measurements (DeepSyncNet $98.9\\%$ vs.\\ $80.4\\%$, DBSTFN $83.5\\%$ vs.\\ $68.6\\%$).")
new_tail = ("Figure~\\ref{fig:claims} places the same effect against the literature: for the "
            "fourteen surveyed methods with reproduced counterparts, the paper-reported headline "
            "number exceeds our same-tier measurement by up to 51.8 points (MSTFDN "
            "$97.0\\%\\to45.3\\%$; TAFN $98.0\\%\\to51.1\\%$) when the reproduction is pooled "
            "across the full task grid---a comparison that dilutes the match, since no surveyed "
            "paper evaluated on ds007554, HEFMI, DSR or NBACK. Restricting the reproduction to "
            "the tasks each paper actually used changes the reading materially "
            "(Table~\\ref{tab:fidelity}): DBSTFN's task-matched reproduction under P1 "
            "\\emph{exceeds} its reported mean (92.5 vs.\\ 83.5 mean; 99.1 on MA alone), and "
            "EFDFNet's MA cell reproduces within 1.1 points (85.7 vs.\\ 84.6). Where the match "
            "fails despite task alignment---EF-Net and DeepSyncNet on WG reproduce 22--25 points "
            "below their reported values---the residual confound is the window schema: our frozen "
            "pipeline imposes one windowing convention on every model, while the papers' own "
            "segmentation (length, stride, overlap) varies and directly controls how much "
            "window-mixing inflates the score. The fidelity evidence therefore comes in two "
            "complementary forms: exact per-paper anchors where the schema is forgiving, and the "
            "harness-ceiling demonstration that the same implementations reach 98.8--99.6 "
            "macro-F1 on Shin'17 MA/MI under P1---the very tasks and protocol tier at which the "
            "literature's headline numbers are reported---so the collapse of those same "
            "implementations under session-held-out evaluation cannot be attributed to weak "
            "reimplementations.")
assert old_tail != new_tail

# ---- F2: insert the fidelity table right after the fig:claims figure block ----
fig_anchor = "\\draftfigure{fig10_claim_vs_reproduced.pdf}"
table_tex = """
\\begin{table}[ht]\\centering\\footnotesize
\\caption{Reproduction fidelity positive controls. Task-matched cells compare each paper's reported score with our reproduction on the tasks that paper actually used, under the same protocol tier. Harness-ceiling cells show the same implementations scoring at the literature's headline range on Shin'17 MA/MI under P1---the tasks and tier behind most published claims---evidence that low session-held-out scores are not reimplementation weakness. $^{m}$paper reports a multi-task mean. Papers report accuracy; we measure macro-F1 (close on near-balanced ceiling cells, conservative under imbalance).\\label{tab:fidelity}}
\\begin{tabular}{lllrrr}
\\toprule
model & task & tier & reported & reproduced & $\\Delta$ \\\\
\\midrule
\\multicolumn{6}{l}{\\emph{task-matched per-paper anchors}}\\\\
DBSTFN & MA & P1 & 83.5$^{m}$ & 99.1 & $+15.6$ \\\\
DBSTFN & MI & P1 & 83.5$^{m}$ & 98.8 & $+15.3$ \\\\
EFDFNet & MA & P1t & 84.6 & 85.7 & $+1.1$ \\\\
EF-Net & WG & P1 & 99.4 & 76.7 & $-22.7$ \\\\
DeepSyncNet & WG & P1 & 98.9 & 73.8 & $-25.1$ \\\\
\\midrule
\\multicolumn{6}{l}{\\emph{harness ceiling on the literature's home tasks (positive control)}}\\\\
EF-Net & MA & P1 & --- & 99.6 & \\\\
EF-Net & MI & P1 & --- & 99.4 & \\\\
DeepSyncNet & MA & P1 & --- & 99.3 & \\\\
DBSTFN & MA & P1 & --- & 99.1 & \\\\
\\bottomrule
\\end{tabular}
\\end{table}
"""

for path in FILES:
    src = io.open(path, encoding='utf-8').read()
    name = path.split('/')[-1]
    ok = []
    if src.count(old_tail) == 1:
        src = src.replace(old_tail, new_tail)
        ok.append('F1-text')
    else:
        print('%s F1-text: anchor count %d' % (name, src.count(old_tail)))
    # insert table after the fig10 line's closing newline
    idx = src.find(fig_anchor)
    if idx >= 0 and 'tab:fidelity' not in src:
        line_end = src.find('\n', idx)
        src = src[:line_end+1] + table_tex + src[line_end+1:]
        ok.append('F2-table')
    elif 'tab:fidelity' in src:
        ok.append('F2-already-present')
    else:
        print('%s F2-table: fig anchor missing' % name)
    io.open(path, 'w', encoding='utf-8').write(src)
    ctrl = sum(1 for ch in src if ord(ch) < 32 and ch != '\n')
    print('%s applied: %s | ctrl: %d' % (name, ok, ctrl))
