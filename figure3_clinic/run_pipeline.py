"""Reproduce the requested figures and supplementary workbook from saved inputs."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("ephys", "behavior", "workbook"), help="Run one stage; workbook requires the ephys CSV export")
    args = parser.parse_args()
    stages = {
        "ephys": ["spectra_date_colorcoded.py", "paper_figure_2_ephys.py"],
        "behavior": ["plot_behavior.py"],
        "workbook": ["build_workbook.py"],
    }
    env = dict(os.environ, MPLBACKEND="Agg")
    env.setdefault("MPLCONFIGDIR", "/tmp/perceptparser-matplotlib")
    for stage, scripts in stages.items():
        if args.only is None or args.only == stage:
            for script in scripts:
                print(f"Running {script}", flush=True)
                subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, env=env, check=True)
    manifest = {
        "stage": args.only or "all",
        "python": sys.version,
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "matplotlib", "specparam", "statsmodels")},
        "inputs_sha256": {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((HERE / "data").rglob("*")) if p.is_file()},
        "workbook_scope": "Regenerate in-clinic SupplementaryTable3; preserve the other six reference sheets.",
        "stimulation_annotation_source": "Saved metadata recovered from both tables in the original spectra PDF; see data/visit_annotations_provenance.json.",
    }
    (HERE / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
