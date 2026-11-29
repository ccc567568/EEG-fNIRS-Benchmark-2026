# Cheap static sanity scan for the manuscript tex files: brace balance,
# begin/end pairing, dollar parity, control characters, per-paragraph math scan.
import io
import re
import sys

for fname in ['main.tex', 'main_icme.tex', 'main_if.tex']:
    path = '/mnt/d/EEG-fNIRS/manuscript/' + fname
    s = io.open(path, encoding='utf-8').read()

    # strip comments (naive: unescaped % to end of line)
    lines = []
    for ln in s.split('\n'):
        out = ''
        i = 0
        while i < len(ln):
            if ln[i] == '%' and (i == 0 or ln[i-1] != '\\'):
                break
            out += ln[i]
            i += 1
        lines.append(out)
    t = '\n'.join(lines)

    ob, cb = t.count('{'), t.count('}')
    begins = re.findall(r'\\begin\{([^}]*)\}', t)
    ends = re.findall(r'\\end\{([^}]*)\}', t)
    from collections import Counter
    cb_, ce_ = Counter(begins), Counter(ends)
    env_diff = {k: (cb_[k], ce_[k]) for k in set(list(cb_) + list(ce_)) if cb_[k] != ce_[k]}

    # dollar scan: count unescaped $ per line, flag odd-count lines
    odd_lines = []
    for no, ln in enumerate(t.split('\n'), 1):
        cnt = 0
        i = 0
        while i < len(ln):
            if ln[i] == '$' and (i == 0 or ln[i-1] != '\\'):
                cnt += 1
            i += 1
        if cnt % 2 == 1 and ln.strip() and not ln.strip().startswith('%'):
            odd_lines.append((no, cnt, ln.strip()[:90]))

    ctrl = sum(1 for ch in s if ord(ch) < 32 and ch != '\n')
    print('==', fname)
    print(' braces open-close:', ob - cb, '| env mismatches:', env_diff if env_diff else 'none',
          '| ctrl:', ctrl, '| odd-dollar lines:', len(odd_lines))
    for no, cnt, txt in odd_lines[:8]:
        print('  L%d (x%d): %s' % (no, cnt, txt))
