"""Run the fixed Figure 2 pipeline; participant data and outputs stay local."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from figure2.data_processing.common import load_config, selected_hemisphere

STAGE_MODULES: dict[str, tuple[str, ...]] = {
    "clinical": ("figure2.data_processing.clinical.pull_raw_data",),
    "qualtrics": ("figure2.data_processing.qualtrics.pull_raw_data",),
    "oura": (
        "figure2.data_processing.oura.pull_raw_data",
        "figure2.data_processing.oura.build_timeseries_df",
        "figure2.data_processing.oura.build_daily_feature_df",
    ),
    "neural": (
        "figure2.data_processing.neural.pull_raw_data",
        "figure2.data_processing.neural.build_timeseries_df",
        "figure2.data_processing.neural.build_daily_feature_df",
    ),
    "associations": (
        "figure2.data_processing.associations.build_behavior_df",
        "figure2.data_processing.associations.run_associations",
    ),
    "corrections": ("figure2.data_processing.associations.run_associations",),
    "figure": ("figure2.plotting.full_figure",),
}
PIPELINE_ORDER = tuple(STAGE_MODULES)


def run_module(
    module: str,
    hemisphere: str,
    *,
    from_cache: bool = False,
    corrections_only: bool = False,
) -> None:
    """Execute one stage module in the active Python environment."""
    print(f"\n[run: {hemisphere}] {module}", flush=True)
    environment = {**os.environ, "MPLBACKEND": "Agg", "FIGURE2_HEMISPHERE": hemisphere}
    arguments = [sys.executable, "-m", module]
    if from_cache:
        arguments.append("--from-cache")
    if corrections_only:
        arguments.append("--corrections-only")
    subprocess.run(arguments, check=True, env=environment)


def run_stage(stage: str, hemisphere: str, from_cache: bool = False) -> None:
    for module in STAGE_MODULES[stage]:
        if stage == "corrections":
            run_module(module, hemisphere, corrections_only=True)
            continue
        if from_cache and (
            stage in {"qualtrics", "oura"} or module.endswith("neural.pull_raw_data")
        ):
            continue
        run_module(module, hemisphere, from_cache=from_cache and stage == "clinical")


def validate_cached_inputs(config: dict, hemispheres: tuple[str, ...]) -> None:
    """Fail before overwriting outputs if an explicit cached rebuild is incomplete."""
    base = Path(config.get("paths", {}).get("results_dir", "results")).expanduser()
    required = (
        "clinical/clinical_scores.csv",
        "qualtrics/qualtrics_scores.csv",
        "oura/daily_features.parquet",
        "oura/met_matrix.parquet",
        "neural/raw_lfp.parquet",
    )
    missing = [
        str(base / h / "misc" / name)
        for h in hemispheres
        for name in required
        if not (base / h / "misc" / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Cached rebuild needs saved source inputs: " + ", ".join(missing)
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one Figure 2 stage or the complete reproducible pipeline."
    )
    parser.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=(*STAGE_MODULES, "all"),
        help="Pipeline stage to run (default: all).",
    )
    parser.add_argument(
        "--hemisphere",
        choices=("left", "right", "both"),
        help="Neural hemisphere (default: config hemisphere, otherwise right).",
    )
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Rebuild from saved inputs without accessing raw-source mounts.",
    )
    args = parser.parse_args()
    if args.from_cache and args.target != "all":
        parser.error("--from-cache is only valid for the complete pipeline.")
    return args


def main() -> None:
    args = parse_args()
    config = load_config()
    choice = args.hemisphere or selected_hemisphere(config)
    hemispheres = ("right", "left") if choice == "both" else (choice,)
    from_cache = getattr(args, "from_cache", False)
    if from_cache:
        validate_cached_inputs(config, hemispheres)
    stages = PIPELINE_ORDER if args.target == "all" else (args.target,)
    for stage in stages:
        if stage == "corrections":
            run_stage(stage, hemispheres[0])
            continue
        for hemisphere in hemispheres:
            run_stage(stage, hemisphere, from_cache)
        if stage == "associations" and args.target == "associations":
            run_stage("corrections", hemispheres[0])
    print(f"\n[done] Hemispheres: {', '.join(hemispheres)}")


if __name__ == "__main__":
    main()
