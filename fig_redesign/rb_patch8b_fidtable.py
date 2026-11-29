# Insert the fidelity table byte-exactly (write-tool authored, no heredoc escaping).
import io

fig_anchor = "\\draftfigure{fig10_claim_vs_reproduced.pdf}"

lines = [
 "",
 "\\begin{table}[ht]\\centering\\footnotesize",
 "\\caption{Reproduction fidelity positive controls. Task-matched cells compare each paper's reported score with our reproduction on the tasks that paper actually used, under the same protocol tier. Harness-ceiling cells show the same implementations scoring at the literature's headline range on Shin'17 MA/MI under P1---the tasks and tier behind most published claims---evidence that low session-held-out scores are not reimplementation weakness. $^{m}$paper reports a multi-task mean. Papers report accuracy; we measure macro-F1 (close on near-balanced ceiling cells, conservative under imbalance).\\label{tab:fidelity}}",
 "\\begin{tabular}{lllrrr}",
 "\\toprule",
 "model & task & tier & reported & reproduced & $\\Delta$ \\\\",
 "\\midrule",
 "\\multicolumn{6}{l}{\\emph{task-matched per-paper anchors}}\\\\",
 "DBSTFN & MA & P1 & 83.5$^{m}$ & 99.1 & $+15.6$ \\\\",
 "DBSTFN & MI & P1 & 83.5$^{m}$ & 98.8 & $+15.3$ \\\\",
 "EFDFNet & MA & P1t & 84.6 & 85.7 & $+1.1$ \\\\",
 "EF-Net & WG & P1 & 99.4 & 76.7 & $-22.7$ \\\\",
 "DeepSyncNet & WG & P1 & 98.9 & 73.8 & $-25.1$ \\\\",
 "\\midrule",
 "\\multicolumn{6}{l}{\\emph{harness ceiling on the literature's home tasks (positive control)}}\\\\",
 "EF-Net & MA & P1 & --- & 99.6 & \\\\",
 "EF-Net & MI & P1 & --- & 99.4 & \\\\",
 "DeepSyncNet & MA & P1 & --- & 99.3 & \\\\",
 "DBSTFN & MA & P1 & --- & 99.1 & \\\\",
 "\\bottomrule",
 "\\end{tabular}",
 "\\end{table}",
]
table_tex = "\n".join(lines) + "\n"

for path in ['/mnt/d/EEG-fNIRS/manuscript/main.tex', '/mnt/d/EEG-fNIRS/manuscript/main_if.tex']:
    src = io.open(path, encoding='utf-8').read()
    name = path.split('/')[-1]
    if '\\label{tab:fidelity}' in src:
        print(name, 'already present, skip')
        continue
    idx = src.find(fig_anchor)
    if idx < 0:
        print(name, 'fig anchor MISSING')
        continue
    line_end = src.find('\n', idx)
    src = src[:line_end+1] + table_tex.lstrip('\n') + src[line_end+1:]
    io.open(path, 'w', encoding='utf-8').write(src)
    ctrl = sum(1 for ch in src if ord(ch) < 32 and ch != '\n')
    print(name, 'inserted | ctrl:', ctrl)
