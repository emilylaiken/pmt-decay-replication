"""
Build every table and figure in the paper from the collected results.

Usage:
    python collect_inputs.py        # once, after the big runs finish
    python run_all.py               # everything (~10 minutes on a laptop)
    python run_all.py table_3 figure_1   # just some outputs
    python run_all.py --skip figure_s4 figure_s5   # everything except these
"""

import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent / 'code'

# Paper order, except that policy_simulation must run before figure_4, table_4
# and figure_s3, text_numbers runs after every table and figure, and
# render_tables (table .tex -> PDF) runs last.
SCRIPTS = [
    # Survey costs first: their medians are the cost inputs of the welfare analysis
    'table_s1', 'table_s2',
    # Main paper
    'table_2', 'table_3', 'figure_1', 'table_5', 'figure_2', 'figure_3',
    'policy_simulation', 'figure_4', 'table_4',
    # Supplementary
    'table_s3', 'table_s4', 'table_s5', 'table_s6', 'table_s7',
    'table_s8', 'table_s9', 'table_s10', 'table_s11',
    'figure_s1', 'figure_s2', 'figure_s3', 'figure_s4', 'figure_s5',
    'figure_s6', 'figure_s7', 'figure_s8', 'figure_s9',
    # Paper captions, labels and notes onto every table (paper_tables/)
    'paper_text',
    # Numbers quoted in the text (reads the outputs above)
    'text_numbers',
    # Table PDFs (needs pdflatex)
    'render_tables',
]

# Plotly's image export (kaleido 1.x, which drives Chrome) can hang
# indefinitely on this machine; cap those scripts so the rest still build.
TIMEOUTS = {'figure_s4': 600, 'figure_s5': 600}


def main():
    args = sys.argv[1:]
    skip = []
    if '--skip' in args:
        i = args.index('--skip')
        args, skip = args[:i], args[i + 1:]
    selected = [s for s in (args or SCRIPTS) if s not in skip]
    # Any table run also gets the paper's captions and notes.
    if any(x.startswith('table_') for x in selected) and 'paper_text' not in selected \
            and 'paper_text' not in skip:
        selected.append('paper_text')
    unknown = [s for s in args + skip if s not in SCRIPTS]
    if unknown:
        sys.exit(f'Unknown script(s): {unknown}. Choose from: {SCRIPTS}')

    failed = []
    for name in selected:
        t0 = time.time()
        try:
            result = subprocess.run([sys.executable, f'{name}.py'], cwd=CODE,
                                    capture_output=True, text=True,
                                    timeout=TIMEOUTS.get(name))
            ok, err = result.returncode == 0, result.stderr
        except subprocess.TimeoutExpired:
            ok, err = False, f'timed out after {TIMEOUTS[name]}s\n'
        status = 'ok' if ok else 'FAILED'
        print(f'{name:<20} {status:<7} {time.time() - t0:6.0f}s')
        if not ok:
            failed.append(name)
            print(err[-2000:])

    if failed:
        sys.exit(f'Failed: {failed}')


if __name__ == '__main__':
    main()
