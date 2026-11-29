# Insert the E2 own-EEG matrix figure after the R2 dose-response paragraph.
import io

anchor_tail = "the realized-contamination rescaling above applies to both arms symmetrically."
fig_block = (
    "\n\\draftfigure{fig_e2_owneeg_matrix.pdf}{Own-EEG-arm dose--response matrix "
    "(\\texttt{scripts/fig\\_e2\\_4model\\_matrix.py} on \\texttt{docs/e2\\_owneeg\\_doseresponse.csv}): "
    "multimodal (solid) versus identical-architecture own-EEG (dashed) mean macro-F1 across "
    "nominal $\\rho$, bands = 95\\% CI over the 87 paired subject--seed observations per cell. "
    "The three window-level recipes show steep multimodal slopes against near-flat EEG arms "
    "($\\Delta$slope annotated per panel, all paired Wilcoxon $p < 10^{-11}$); the "
    "channels-input CAAL-v2 column joins automatically once the merged ledger absorbs its "
    "rows---its verified flat response is reported in the text.}\\label{fig:e2owneeg}\n"
)

for path in ['/mnt/d/EEG-fNIRS/manuscript/main.tex', '/mnt/d/EEG-fNIRS/manuscript/main_if.tex']:
    src = io.open(path, encoding='utf-8').read()
    name = path.split('/')[-1]
    if 'fig:e2owneeg' in src:
        print(name, 'already present')
        continue
    idx = src.find(anchor_tail)
    if idx < 0:
        print(name, 'anchor MISSING')
        continue
    end = idx + len(anchor_tail)
    src = src[:end] + fig_block.rstrip('\n') + src[end:]
    io.open(path, 'w', encoding='utf-8').write(src)
    ctrl = sum(1 for ch in src if ord(ch) < 32 and ch != '\n')
    print(name, 'figure inserted | ctrl:', ctrl)
