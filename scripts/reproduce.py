#!/usr/bin/env python3
"""Run an explicitly selected paper analysis in its own Python environment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    'figure2': ('figure2_chronic', [['run.py', '--hemisphere', 'both'], ['-m', 'figure2.plotting.supplementary_table']]),
    'figure2-cached': ('figure2_chronic', [['run.py', '--hemisphere', 'both', '--from-cache'], ['-m', 'figure2.plotting.supplementary_table']]),
    'figure1-timeline': ('figure1_overview/clinical_score_timeline', [['plot_trbd001_timeline.py']]),
    'figure5-sleep': ('figure5_sleep', [['run_all.py']]),
    'figure3': ('figure3_clinic', [['run_pipeline.py']]),
    'figure3-refit-fau': ('figure3_clinic', [['refit_fau.py']]),
    'supplementary10': ('figure4_neural', [['src/pipeline/analyze_baseline_contact_configurations.py']]),
    'supplementary10-refit': ('figure4_neural', [['src/pipeline/analyze_baseline_contact_configurations.py', '--refit']]),
    'figure4-neural-cached': ('figure4_neural', [['run_pipeline.py', '--from-stage', 'plots']]),
    'figure4-neural-full': ('figure4_neural', [['run_pipeline.py', '--force-spectra', '--jobs', '2']]),
    'figure4-speaker': ('nbu_audio/diarization', [['compile_TRBD001_all_visits.py']]),
    'figure4-affect': ('nbu_audio/affect', [
        ['analyze_NBU_audio.py', '--window-minutes', '5'],
        ['analyze_NBU_audio.py', '--window-minutes', '5', '--correction', 'bonferroni', '--correction-scope', 'all'],
        ['create_NBU_summary_table.py']]),
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=TASKS)
    p.add_argument('--python', default=sys.executable, help='Interpreter with this section dependencies installed')
    args = p.parse_args()
    if '/' in args.python:
        args.python = str(Path(args.python).absolute())
    folder, commands = TASKS[args.task]
    work = ROOT / folder
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env.setdefault('MPLCONFIGDIR', '/tmp/trbd-paper-matplotlib')
    logs = ROOT / 'metadata/runs'; logs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    report = {'task': args.task, 'cwd': str(work), 'python': args.python, 'commands': []}
    code = 0
    for i, command in enumerate(commands):
        log = logs / f'{stamp}_{args.task}_{i}.log'
        start = time.monotonic()
        print(f'Running {command} in {work}; log: {log}', flush=True)
        with log.open('w') as out:
            result = subprocess.run([args.python, *command], cwd=work, env=env, stdout=out, stderr=subprocess.STDOUT)
        report['commands'].append({'argv': [args.python, *command], 'returncode': result.returncode,
                                   'seconds': round(time.monotonic()-start, 2), 'log': str(log.relative_to(ROOT))})
        if result.returncode:
            print(log.read_text()[-4000:]); code = result.returncode; break
    report['passed'] = code == 0
    (logs / f'{stamp}_{args.task}.json').write_text(json.dumps(report, indent=2)+'\n')
    raise SystemExit(code)

if __name__ == '__main__':
    main()
