"""Build overleaf/ from manuscript/ with all LaTeX comments removed.

The .tex source is uploaded to DSS, so internal drafting notes must not ship.
Rules:
  * a line whose first non-space character is % is dropped entirely
  * otherwise the line is truncated at the first UNESCAPED %, and a bare '%'
    is kept, because a trailing % suppresses the following newline and
    removing it would insert spaces into the typeset output
Verifies the stripped build has the same page count as the annotated one,
then scans the anonymised files for author identity.

Run:  python -I tools/strip_comments.py     (from the package root)
"""
import io, os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(os.path.join(__file__, '..')))
SRC, DST = os.path.join(ROOT, 'manuscript'), os.path.join(ROOT, 'overleaf')
IDENTITY = ['Deepan', 'Jayaraman', 'Renjith', 'Ramachandran', 'Ramesh',
            'Kuruva', 'deepanjayram', 'IIM', 'Kozhikode', 'IIT Bombay']
ANON_SKIP = {'title_page.tex'}          # editor-only, identity belongs there


def strip_line(line):
    out, i, n = [], 0, len(line)
    while i < n:
        c = line[i]
        if c == chr(92) and i + 1 < n:
            out.append(line[i:i + 2]); i += 2; continue
        if c == '%':
            return ''.join(out) + '%'   # keep bare % (newline suppression)
        out.append(c); i += 1
    return ''.join(out)


def strip_text(s):
    keep = []
    for line in s.split('\n'):
        if line.lstrip().startswith('%'):
            continue
        keep.append(strip_line(line))
    return '\n'.join(keep)


def pages(pdf):
    return len(re.findall(rb'/Type\s*/Page[^s]', open(pdf, 'rb').read()))


def build(folder, jobname):
    for _ in range(2):
        subprocess.run(['pdflatex', '-interaction=nonstopmode',
                        '-jobname=' + jobname, 'main'],
                       cwd=folder, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    return pages(os.path.join(folder, jobname + '.pdf'))


def main():
    os.makedirs(os.path.join(DST, 'figures'), exist_ok=True)
    n = 0
    for f in sorted(os.listdir(SRC)):
        if not f.endswith('.tex'):
            continue
        s = io.open(os.path.join(SRC, f), encoding='utf-8').read()
        io.open(os.path.join(DST, f), 'w', encoding='utf-8').write(strip_text(s))
        n += 1
    for f in os.listdir(os.path.join(ROOT, 'figures')):
        if f.startswith('fig'):
            shutil.copy2(os.path.join(ROOT, 'figures', f),
                         os.path.join(DST, 'figures', f))
    print('stripped %d .tex files' % n)

    a, b = build(SRC, '_chk'), build(DST, '_chk')
    print('annotated build : %d pages' % a)
    print('stripped build  : %d pages' % b)
    print('IDENTICAL' if a == b else '*** PAGE COUNT DIFFERS ***')

    print('\nleak check on the anonymised files:')
    hits = []
    for f in sorted(os.listdir(DST)):
        if not f.endswith('.tex') or f in ANON_SKIP:
            continue
        t = io.open(os.path.join(DST, f), encoding='utf-8').read()
        for name in IDENTITY:
            if name in t:
                hits.append('%s -> %s' % (f, name))
    print('   clean' if not hits else '\n'.join('   ' + h for h in hits))

    for folder in (SRC, DST):
        for f in os.listdir(folder):
            if f.startswith('_chk.'):
                os.remove(os.path.join(folder, f))
    return 0 if a == b and not hits else 1


sys.exit(main())
