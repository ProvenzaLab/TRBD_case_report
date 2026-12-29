#!/usr/bin/env python3
"""Extract predefined example snippets and resample to mono 16k WAV.

This script uses the sleep/lounge file list and time ranges from timon_preprocess.md,
extracts those snippets from source audio (wav/mp3/flac/...), and writes outputs to:
  files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/sleep
  files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/lounge
"""

from __future__ import annotations

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text

from dataclasses import dataclass
from pathlib import Path
import re
import sys

import librosa
import soundfile as sf


TARGET_SR = 16000
OUTPUT_ROOT = Path(_private_text("files_NBU_TRBD001_{{PRIVATE_VALUE_008}}/example_sample_files"))


@dataclass(frozen=True)
class ClipSpec:
    category: str
    source_path: str
    ranges: tuple[str, ...]


CLIP_SPECS: tuple[ClipSpec, ...] = (
    ClipSpec(
        category="sleep",
        source_path=_private_text("/mnt/datalake/data/TRBD-53761/TRBD001/NBU/{{PRIVATE_VALUE_008}}/audio/sleep/01-260219_2000.wav"),
        ranges=("12.00-12.30", "25.20-25.28"),
    ),
    ClipSpec(
        category="sleep",
        source_path=_private_text("/mnt/datalake/data/TRBD-53761/TRBD001/NBU/{{PRIVATE_VALUE_008}}/audio/sleep/01-260219_2027.wav"),
        ranges=("07.35-08.00", "08.00-08.20", "09.00-09.10"),
    ),
    ClipSpec(
        category="lounge",
        source_path=_private_text("/mnt/datalake/data/TRBD-53761/TRBD001/NBU/{{PRIVATE_VALUE_008}}/audio/lounge/01-260219_1001.wav"),
        ranges=("0.50-1.10", "1.10-1.20", "1.40-1.58", "18.15-18.35", "9.18-9.34"),
    ),
    ClipSpec(
        category="lounge",
        source_path=_private_text("/mnt/datalake/data/TRBD-53761/TRBD001/NBU/{{PRIVATE_VALUE_008}}/audio/lounge/01-260219_1611.wav"),
        ranges=("0.10-0.20",),
    ),
)


def parse_mm_ss(token: str) -> float:
    """Parse a time token like '12.30' as 12m30s -> 750.0 seconds.

    Accepts light formatting noise, e.g. spaces and ':' separators.
    """
    cleaned = token.strip().replace(":", ".")
    match = re.search(r"(\d+)\.(\d{1,2})", cleaned)
    if not match:
        raise ValueError(f"Invalid time token: {token!r}")

    minutes = int(match.group(1))
    seconds = int(match.group(2))
    if seconds >= 60:
        raise ValueError(f"Invalid second value in token: {token!r}")

    return float(minutes * 60 + seconds)


def parse_range(raw_range: str) -> tuple[float, float]:
    """Parse a time range string like '12.00 - 12.30' into seconds."""
    # Accept occasional typos like "0.10-0-20" by extracting two mm.ss tokens.
    matches = re.findall(r"\d+\.\d{1,2}", raw_range.replace(" ", ""))
    if len(matches) != 2:
        raise ValueError(f"Invalid time range: {raw_range!r}")

    start = parse_mm_ss(matches[0])
    end = parse_mm_ss(matches[1])
    if end <= start:
        raise ValueError(f"End time must be greater than start in range: {raw_range!r}")

    return start, end


def resolve_source(source_path: str) -> Path:
    """Return the source path if it exists, with optional extension fallback."""
    path = Path(source_path)
    if path.exists():
        return path

    # If only the extension differs, try common audio formats.
    if path.suffix.lower() == ".wav":
        for alt_ext in (".mp3", ".flac", ".m4a"):
            alt = path.with_suffix(alt_ext)
            if alt.exists():
                return alt

    raise FileNotFoundError(f"Source file does not exist: {source_path}")


def safe_time_tag(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}m{secs:02d}s"


def extract_one_snippet(source_path: Path, output_path: Path, start_s: float, end_s: float) -> None:
    duration_s = end_s - start_s
    audio, sr = librosa.load(
        str(source_path),
        sr=TARGET_SR,
        mono=True,
        offset=start_s,
        duration=duration_s,
    )
    if audio.size == 0:
        raise RuntimeError(
            f"No audio decoded for {source_path} at range {start_s:.2f}-{end_s:.2f} sec"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, sr)


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    output_root = (base_dir / OUTPUT_ROOT).resolve()

    print(f"Output root: {output_root}")
    print(f"Target sample rate: {TARGET_SR} Hz")

    created = 0
    for spec in CLIP_SPECS:
        source = resolve_source(spec.source_path)
        stem = source.stem

        for idx, raw in enumerate(spec.ranges, start=1):
            start_s, end_s = parse_range(raw)
            out_name = (
                f"{stem}_snippet_{idx:02d}_{safe_time_tag(start_s)}_to_{safe_time_tag(end_s)}.wav"
            )
            out_path = output_root / spec.category / out_name

            extract_one_snippet(source, out_path, start_s, end_s)
            print(f"wrote: {out_path}")
            created += 1

    print(f"Done. Created {created} snippet files.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
