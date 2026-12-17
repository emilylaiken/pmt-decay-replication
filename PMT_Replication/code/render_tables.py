"""
Render every LaTeX table in output/tables/ to a standalone PDF.

Each Table_<n>.tex is wrapped in a minimal article document and compiled with
pdflatex into output/tables/pdf/Table_<n>.pdf. Wide tables (those that overflow
a portrait page) are recompiled on a landscape page.

The .tex files are written for the paper, which supplies the bibliography and
figure labels. For these previews:
  * \\citet{key} / \\citep{key} print an author-year label built from the key
    (e.g. grosh2022revisiting -> Grosh (2022));
  * \\ref{label} prints the paper's number for known labels, else the label;
  * captions are numbered from the file name (Table_S3.tex -> Table S3).

Inputs : output/tables/*.tex (run the table scripts first)
Outputs: output/tables/pdf/Table_<n>.pdf
Requires pdflatex (TeX Live / MacTeX) with booktabs, makecell, multirow.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPL_ROOT = Path(__file__).resolve().parents[1]
TABLES = REPL_ROOT / 'output' / 'tables'
PDF_DIR = TABLES / 'pdf'

# Labels referenced from table notes -> number shown in the paper.
REF_LABELS = {
    'figure:utility': '4',
    'tab:accuracy_by_model': 'S5',
    'tabel:robustmodeldecay': '5',
}

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[%s, margin=0.6in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{booktabs, makecell, multirow, array, graphicx, amsmath, amssymb}
\usepackage{float, setspace, threeparttable}
\usepackage{caption}
\captionsetup{font={footnotesize,stretch=1.0}}
\pagestyle{empty}
\begin{document}
"""


def cite_label(key, parens):
    m = re.match(r'([a-zA-Z]+)(\d{4})', key)
    if not m:
        return f'({key})' if parens else key
    author, year = m.group(1).capitalize(), m.group(2)
    return f'({author} {year})' if parens else f'{author} ({year})'


def prepare(tex):
    tex = re.sub(r'\\citet\{([^}]*)\}',
                 lambda m: ', '.join(cite_label(k.strip(), False) for k in m.group(1).split(',')), tex)
    tex = re.sub(r'\\citep\{([^}]*)\}',
                 lambda m: '(' + '; '.join(cite_label(k.strip(), False).replace(' (', ' ').rstrip(')')
                                           for k in m.group(1).split(',')) + ')', tex)
    # A line break straight after a caption is an error in LaTeX (Table 5 has
    # one; the paper compiles past it). Drop it here.
    tex = re.sub(r'(\\caption\{[^\n]*\})\s*\\\\(\[[^]]*\])?', r'\1', tex)
    # Paper labels are fig:<number> / tab:<number> (since 2026-12-16).
    tex = re.sub(r'\\ref\{([^}]*)\}', lambda m: REF_LABELS.get(
        m.group(1), re.sub(r'^(fig|tab):', '', m.group(1)).replace('_', r'\_')), tex)
    return tex


def compile_pdf(body, orientation, workdir, number):
    src = workdir / 'table.tex'
    numbering = '\\renewcommand{\\thetable}{%s}\n' % number
    src.write_text(PREAMBLE % orientation + numbering + body + '\n\\end{document}\n')
    result = subprocess.run(
        ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'table.tex'],
        cwd=workdir, capture_output=True, text=True)
    log = (workdir / 'table.log').read_text(errors='ignore') if (workdir / 'table.log').exists() else ''
    overfull = [float(x) for x in re.findall(r'Overfull \\hbox \(([\d.]+)pt too wide\)', log)]
    return result.returncode == 0, max(overfull, default=0.0), log


def main():
    if shutil.which('pdflatex') is None:
        sys.exit('pdflatex not found: install MacTeX/TeX Live to render the tables.')
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    failures = []
    for tex_path in sorted(TABLES.glob('*.tex')):
        body = prepare(tex_path.read_text())
        number = tex_path.stem.replace('Table_', '')   # e.g. 4, S3
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ok, overfull, log = compile_pdf(body, 'portrait', tmp, number)
            orientation = 'portrait'
            if ok and overfull > 1:
                ok, overfull, log = compile_pdf(body, 'landscape', tmp, number)
                orientation = 'landscape'
            if not ok:
                errors = [l for l in log.splitlines() if l.startswith('!')]
                failures.append(tex_path.name)
                print(f'FAILED {tex_path.name}: {errors[:3]}')
                continue
            out = PDF_DIR / (tex_path.stem + '.pdf')
            shutil.copy(tmp / 'table.pdf', out)
            note = f' (still {overfull:.0f}pt too wide)' if overfull > 1 else ''
            print(f'Saved {out.relative_to(REPL_ROOT)} [{orientation}]{note}')
    if failures:
        sys.exit(f'{len(failures)} table(s) failed: {", ".join(failures)}')


if __name__ == '__main__':
    main()
