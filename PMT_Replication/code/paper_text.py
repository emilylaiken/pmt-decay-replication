"""
Give every generated table the paper's caption, label and notes.

The table scripts write output/tables/Table_<n>.tex with their own (older)
captions and notes. The paper's wording is edited on Overleaf, so this step
keeps each script's tabular block (the numbers) and takes everything before
`\\begin{tabular` and after `\\end{tabular...}` from the paper's copy in
paper_tables/Table_<n>.tex.

To pick up new caption edits from Overleaf, copy the paper's tables/Table_*.tex
into paper_tables/ (or run: python code/paper_text.py --refresh <overleaf dir>).
Runs after every table script in run_all.py.
"""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / 'paper_tables'
TABLES = HERE.parent / 'output' / 'tables'

BEGIN = re.compile(r'\\begin\{tabular')
END = re.compile(r'\\end\{tabular[*x]?\}')


def split(text, name):
    b = [m.start() for m in BEGIN.finditer(text)]
    e = [m.end() for m in END.finditer(text)]
    if len(b) != 1 or len(e) != 1:
        raise ValueError(f'{name}: expected one tabular block, found {len(b)}/{len(e)}')
    return text[:b[0]], text[b[0]:e[0]], text[e[0]:]


def apply(table_file):
    paper_file = PAPER / table_file.name
    if not paper_file.exists():
        print(f'{table_file.name}: no paper copy, left as generated')
        return
    prefix, _, suffix = split(paper_file.read_text(), paper_file.name)
    _, body, _ = split(table_file.read_text(), table_file.name)
    table_file.write_text(prefix + body + suffix)
    print(f'{table_file.name}: paper caption and notes applied')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--refresh':
        for f in sorted(Path(sys.argv[2], 'tables').glob('Table_*.tex')):
            shutil.copy(f, PAPER / f.name)
        print(f'Copied paper tables from {sys.argv[2]}')
    for f in sorted(TABLES.glob('Table_*.tex')):
        apply(f)
