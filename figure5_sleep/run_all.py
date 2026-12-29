"""Draw every figure into figures/ and write the statistics tables into tables/.

Every supplied figure and table script is run; any failure produces a nonzero exit status.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == '__main__':
    failed = []
    for script in [*sorted(HERE.glob('fig*.py')), HERE / 'stats_tables.py']:
        print(f'\n{script.name}', flush=True)
        if subprocess.run([sys.executable, str(script)]).returncode:
            failed.append(script.name)
    print(f'\nNot done: {", ".join(failed)}' if failed else '\nAll figures and tables done')
    sys.exit(bool(failed))
