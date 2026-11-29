# Add \emergencystretch=2em after the float package line in main.tex and main_if.tex.
import io

for path in ['/mnt/d/EEG-fNIRS/manuscript/main.tex', '/mnt/d/EEG-fNIRS/manuscript/main_if.tex']:
    src = io.open(path, encoding='utf-8').read()
    name = path.split('/')[-1]
    if 'emergencystretch' in src:
        print(name, 'already present')
        continue
    anchor = '\\usepackage{float}\n'
    idx = src.find(anchor)
    if idx < 0:
        print(name, 'float anchor missing')
        continue
    ins = idx + len(anchor)
    src = src[:ins] + '\\emergencystretch=2em\n' + src[ins:]
    io.open(path, 'w', encoding='utf-8').write(src)
    ctrl = sum(1 for ch in src if ord(ch) < 32 and ch != '\n')
    print(name, 'inserted | ctrl:', ctrl)
