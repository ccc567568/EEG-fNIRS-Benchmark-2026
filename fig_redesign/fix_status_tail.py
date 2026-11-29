# Repair the corrupted tail of REBUTTAL_REVISION_STATUS_20261126.md:
# truncate everything from the corrupted "2026-11-29" block onward and rewrite it correctly.
import io

P = '/mnt/d/EEG-fNIRS/docs/REBUTTAL_REVISION_STATUS_20261126.md'
src = io.open(P, encoding='utf-8').read()

# corruption begins at the appended block; find its start marker
marker = '## 2026-11-29'
idx = src.find(marker)
if idx < 0:
    # maybe the block header itself got mangled; find last good section end
    idx = src.find('undef refs: 0')
    print('marker not found, fallback idx:', idx)
else:
    # keep everything before the marker
    src = src[:idx]

clean_tail = """## 2026-11-29 终版收尾（论文 agent）
- **Q5 保真度表已入稿**（tab:fidelity，main+IF）：任务匹配后 DBSTFN 复现 92.5 vs 83.5 **超预期**、EFDFNet-MA 85.7 vs 84.6 差 1.1pp；harness-ceiling 正对照 EF-Net/DeepSyncNet/DBSTFN 在 Shin'17 MA/MI P1 达 98.8-99.6 macro-F1——证明低 P2/P3 分不是复现实现弱。同时修正了原正文的任务稀释错误（池化 68.6→任务匹配 92.5）。诚实披露：EF-Net/DeepSyncNet WG 格差 22-25pt，归因于窗 schema 差异（窗长/步距/重叠控制泄漏膨胀幅度）。
- **E2 四模型矩阵图**（fig:e2owneeg）已入稿：scripts/fig_e2_4model_matrix.py 一键生成。**caal 数据同步后重跑该脚本即自动扩展为四列**——当前三列（caal 逐 rho 均值在 czc26 未同步）。
- **Overfull 修复**：emergencystretch=2em + 长 texttt 路径允许断点——IF 43→6（最大 96pt→32pt）、main 5→2。残余均为 reproducibility 段高密度路径枚举，preprint 可接受。
- **编译终态**：main 46 页 / ICME 6 页（0 溢出）/ IF 74 页，全部 0 未定义引用 0 致命错误。构建管线 ~/build/build_all.sh（原生 WSL TeX Live 2026，绕开 interop）。
"""
src = src.rstrip() + '\n\n' + clean_tail
io.open(P, 'w', encoding='utf-8').write(src)
print('repaired; tail verified:')
print(src[-260:])
