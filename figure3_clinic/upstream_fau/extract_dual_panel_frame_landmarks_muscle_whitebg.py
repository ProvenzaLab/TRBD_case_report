#!/usr/bin/env python3
"""
Extract one or more timestamped frames and export the top two feature panels:
1) Left panel: face bounding box + MediaPipe landmarks
2) Right panel: AU overlay only, colored to match AU graph palette
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

# Optional absolute path to AUCanvas repo root.
# Example:
# AUCANVAS_REPO_PATH = "/projects/AIFMH/Restricted/BCM/bezolge1/openface_video_pipeline_scripts/scripts/AUCanvas"
AUCANVAS_REPO_PATH: Optional[str] = "/projects/AIFMH/Restricted/BCM/bezolge1/openface_video_pipeline_scripts/AUCanvas"
DEFAULT_AU_ORDER = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10",
    "AU12", "AU14", "AU15", "AU17", "AU18", "AU20", "AU23", "AU24",
    "AU25", "AU26", "AU27", "AU28", "AU45",
]

AU_LINE_COLORS_BGR = [
    (180, 119, 31),
    (14, 127, 255),
    (44, 160, 44),
    (40, 39, 214),
    (189, 103, 148),
    (75, 86, 140),
    (194, 119, 227),
    (127, 127, 127),
    (34, 189, 188),
    (207, 190, 23),
    (99, 121, 57),
    (16, 74, 129),
    (110, 39, 93),
    (69, 57, 72),
    (214, 158, 222),
]

def save_au_legend(
    active_aus: set[str],
    au_color_map: dict[str, tuple[int, int, int]],
    output_path: Path,
    mode: str = "both",  # "vertical", "horizontal", or "both"
):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not active_aus:
        print("[WARN] No AUs for legend")
        return

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    labels = sorted(active_aus)

    handles = []
    for au in labels:
        b, g, r = au_color_map[au]
        color = (r / 255.0, g / 255.0, b / 255.0)
        handles.append(Line2D([0], [0], color=color, lw=3, label=au))

    def save_variant(ncol: int, fig_size, suffix: str):
        fig = plt.figure(figsize=fig_size)
        fig.legend(
            handles=handles,
            loc="center",
            ncol=ncol,
            frameon=False,
        )
        plt.axis("off")

        out = output_path.with_name(f"{output_path.stem}__{suffix}.pdf")
        plt.savefig(out, format="pdf", bbox_inches="tight")
        plt.close(fig)

        print(f"[OK] Saved legend {suffix}: {out}")

    # --- vertical: one label per row ---
    if mode in ("vertical", "both"):
        save_variant(
            ncol=1,
            fig_size=(3, max(2, len(labels) * 0.35)),
            suffix="legend_vertical",
        )

    # --- horizontal: all labels in one row ---
    if mode in ("horizontal", "both"):
        save_variant(
            ncol=len(labels),
            fig_size=(max(6, len(labels) * 0.8), 1.5),
            suffix="legend_horizontal",
        )

def save_au_timeseries_full_video(
    au_lookup: dict[int, dict[str, object]],
    fps: float,
    output_path: Path,
    active_aus: set[str],
    au_color_map: dict[str, tuple[int, int, int]],
):
    import matplotlib.pyplot as plt

    if not active_aus:
        print("[WARN] No AUs to plot → skipping full video plot")
        return

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    # sort frames to preserve time ordering
    frame_indices = sorted(au_lookup.keys())

    times = []
    values = {au: [] for au in active_aus}

    for fidx in frame_indices:
        row = au_lookup.get(fidx)
        if row is None:
            continue

        t = fidx / fps
        au_vals = collect_au_values(row)

        times.append(t)

        for au in active_aus:
            values[au].append(float(au_vals.get(au, 0.0)))

    if not times:
        print("[WARN] No AU data found")
        return

    plt.figure(figsize=(12, 4))

    start_sec = 0.0
    end_sec = 475.0

    start_frame = int(round(start_sec * fps))
    end_frame = int(round(end_sec * fps))

    times = []
    values = {au: [] for au in active_aus}

    for fidx in range(start_frame, end_frame + 1):
        t = fidx / fps
        row = au_lookup.get(fidx)

        if row is None:
            times.append(t)
            for au in active_aus:
                values[au].append(0.0)
            continue

        au_vals = collect_au_values(row)

        times.append(t)
        for au in active_aus:
            values[au].append(float(au_vals.get(au, 0.0)))

    for au in sorted(active_aus):
        if len(values[au]) != len(times):
            continue

        b, g, r = au_color_map[au]
        color = (r / 255.0, g / 255.0, b / 255.0)

        plt.plot(
            times,
            values[au],
            color=color,
            linewidth=0.8,
        )

    plt.xlim(0, 475)
    plt.xlabel("Time (s)")
    plt.ylabel("AU Intensity")
    plt.title("AU Intensities (Full Video)")
    plt.tight_layout()

    plt.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close()

def build_au_color_map(au_labels: list[str]) -> dict[str, tuple[int, int, int]]:
    """
    Map AUs to OpenCV JET colormap with evenly spaced indices.
    Returns BGR tuples (consistent with rest of your pipeline).
    """
    import cv2
    import numpy as np

    labels = sorted(au_labels)
    n = len(labels)

    if n == 0:
        return {}

    # evenly spaced values in [0, 255]
    vals = np.linspace(0, 255, n).astype(np.uint8)

    # apply JET colormap
    colors = cv2.applyColorMap(vals.reshape(-1, 1), cv2.COLORMAP_JET)
    colors = colors.reshape(-1, 3)  # shape: (n, 3) in BGR

    return {label: tuple(int(c) for c in colors[i]) for i, label in enumerate(labels)}

def save_au_timeseries_plot(
    au_lookup: dict[int, dict[str, object]],
    center_time: float,
    fps: float,
    output_path: Path,
    active_aus: set[str],
    au_color_map: dict[str, tuple[int, int, int]],
    window_sec: float,
):
    import matplotlib.pyplot as plt

    if not active_aus:
        print(f"[WARN] No active AUs at t={center_time:.3f}s → skipping plot")
        return

    # --- enforce vector-safe rendering ---
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    start_frame = int(round((center_time - window_sec) * fps))
    end_frame = int(round((center_time + window_sec) * fps))

    times = []
    values = {au: [] for au in active_aus}

    for fidx in range(start_frame, end_frame + 1):
        row = au_lookup.get(fidx)
        if row is None:
            continue

        t = fidx / fps
        au_vals = collect_au_values(row)

        times.append(t - center_time)  # center at 0

        for au in active_aus:
            values[au].append(float(au_vals.get(au, 0.0)))

    if not times:
        print(f"[WARN] No AU samples in window for t={center_time:.3f}s")
        return

    plt.figure(figsize=(10, 4))

    # --- plot ONLY active AUs, with matching colors ---
    for au in sorted(active_aus):
        if len(values[au]) != len(times):
            continue

        b, g, r = au_color_map[au]
        color = (r / 255.0, g / 255.0, b / 255.0)

        plt.plot(
            times,
            values[au],
            label=au,
            color=color,
            linewidth=2,
        )

    # center marker (safe for vector)
    plt.axvline(0.0, linestyle="--", linewidth=1)

    plt.xlabel("Time (s, centered)")
    plt.ylabel("AU Intensity")
    plt.title(f"Active AUs around t={center_time:.2f}s")

    #plt.legend(ncol=min(4, len(active_aus)), fontsize=8)
    plt.tight_layout()

    # --- FORCE vector PDF ---
    plt.savefig(
        output_path,
        format="pdf",
        bbox_inches="tight",
    )
    plt.close()


def finite_float(value: object) -> float:
    try:
        f = float(value)
        if np.isnan(f) or np.isinf(f):
            return np.nan
        return float(f)
    except Exception:
        return np.nan


def detect_frame_column(df: pd.DataFrame) -> Optional[str]:
    for col in ["frame", "frame_zero_based", "frame_idx", "frame_id", "index", "idx", "Frame"]:
        if col in df.columns:
            return col
    return None


def detect_time_column(df: pd.DataFrame) -> Optional[str]:
    for col in ["time_sec", "timestamp_sec", "timestamp", "time", "t_sec", "TimeSec", "Time"]:
        if col in df.columns:
            return col
    return None


def build_row_lookup(df: pd.DataFrame, *, render_fps: float) -> dict[int, dict[str, object]]:
    frame_col = detect_frame_column(df) or "frame"
    fps_safe = max(float(render_fps), 1e-6)

    time_col = detect_time_column(df)
    if time_col is not None:
        lookup: dict[int, dict[str, object]] = {}
        best_err_by_key: dict[int, float] = {}
        for idx, row in df.iterrows():
            row_dict = row.to_dict()
            t = finite_float(row_dict.get(time_col, np.nan))
            if np.isnan(t):
                continue
            key = int(round(t * fps_safe))
            err = abs((key / fps_safe) - t)
            prev = best_err_by_key.get(key)
            if prev is None or err < prev:
                lookup[key] = row_dict
                best_err_by_key[key] = err
        if lookup:
            return lookup

    lookup: dict[int, dict[str, object]] = {}
    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        key_float = finite_float(row_dict.get(frame_col, idx))
        if np.isnan(key_float):
            continue
        lookup[int(round(key_float))] = row_dict
    return lookup


def canonical_au_name(name: str) -> Optional[str]:
    cleaned = name.strip().upper().replace("-", "_").replace(" ", "_")
    patterns = [
        r"^(?:FAU|AU)_?0*([0-9]{1,2})$",
        r"^(?:FAU|AU)_?0*([0-9]{1,2})_(?:R|INTENSITY|SCORE)$",
        r"^ACTION_UNIT_?0*([0-9]{1,2})$",
    ]
    for pattern in patterns:
        m = re.match(pattern, cleaned)
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= 99:
                return f"AU{idx:02d}"
    return None


def collect_au_values(row: dict[str, object]) -> dict[str, float]:
    values: dict[str, float] = {}
    for key, value in row.items():
        if not isinstance(key, str):
            continue
        canon = canonical_au_name(key)
        if canon is None or key.lower().endswith("_c"):
            continue
        try:
            if pd.isna(value):
                continue
        except Exception:
            pass
        v = finite_float(value)
        if np.isnan(v):
            continue
        if canon in values:
            values[canon] = max(values[canon], float(v))
        else:
            values[canon] = float(v)
    return values


def au_sort_key(label: str, preferred: list[str]) -> tuple[int, int]:
    rank = {k: i for i, k in enumerate(preferred)}
    if label in rank:
        return (0, rank[label])
    return (1, int(label[2:]))


def build_au_labels_from_csv(au_csv: Path) -> list[str]:
    df = pd.read_csv(au_csv, nrows=1)
    labels: set[str] = set()
    for col in df.columns:
        if not isinstance(col, str):
            continue
        if col.lower().endswith("_c"):
            continue
        canon = canonical_au_name(col)
        if canon is not None:
            labels.add(canon)
    return sorted(labels, key=lambda x: au_sort_key(x, DEFAULT_AU_ORDER))

# OLD COLORWAY
#def build_au_color_map(au_labels: list[str]) -> dict[str, tuple[int, int, int]]:
#    return {label: AU_LINE_COLORS_BGR[i % len(AU_LINE_COLORS_BGR)] for i, label in enumerate(au_labels)}


def pt(lms: np.ndarray, idx: int) -> np.ndarray:
    return lms[idx].astype(np.float32)


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) * 0.5


def to_int_pts(points: np.ndarray) -> np.ndarray:
    return np.round(points).astype(np.int32)


def polygon_mask(shape: tuple[int, int], polygon: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [to_int_pts(polygon)], 255)
    return mask


def ellipse_mask(shape: tuple[int, int], center: np.ndarray, axes: tuple[float, float], angle_deg: float = 0.0) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    center_i = tuple(np.round(center).astype(int).tolist())
    axes_i = tuple(max(1, int(round(v))) for v in axes)
    cv2.ellipse(mask, center_i, axes_i, angle_deg, 0, 360, 255, -1)
    return mask


def add_colored_mask(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    if mask.max() == 0:
        return
    overlay = img.copy()
    overlay[mask > 0] = color
    blended = cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0)
    img[mask > 0] = blended[mask > 0]


def draw_title(frame: np.ndarray, title: str) -> None:
    cv2.rectangle(frame, (0, 0), (360, 36), (20, 20, 20), -1)
    cv2.putText(frame, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)


def draw_no_face_mode(frame: np.ndarray) -> None:
    # White canvas mode for both panels.
    frame[:, :] = (255, 255, 255)
    cv2.putText(frame, "No face detected", (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)


def new_panel_base(frame: np.ndarray) -> np.ndarray:
    # Always render on a white background (no blurred/source video backdrop).
    return np.full_like(frame, 255)


def draw_landmarks_render_style(
    frame: np.ndarray,
    multi_face_landmarks,
) -> None:
    if not multi_face_landmarks:
        return

    frame_h, frame_w = frame.shape[:2]

    for face_landmarks in multi_face_landmarks:
        for landmark in face_landmarks.landmark:
            x = int(round(float(landmark.x) * frame_w))
            y = int(round(float(landmark.y) * frame_h))
            if 0 <= x < frame_w and 0 <= y < frame_h:
                cv2.circle(frame, (x, y), 2, (255, 0, 255), -1, lineType=cv2.LINE_AA)


def resolve_aucanvas_root() -> Path:
    if AUCANVAS_REPO_PATH:
        return Path(AUCANVAS_REPO_PATH).expanduser().resolve()
    return (Path(__file__).resolve().parent / "AUCanvas").resolve()


def init_mediapipe_face_landmarker():
    try:
        import mediapipe as mp
    except Exception as exc:
        raise ImportError("Install mediapipe==0.10.14 for AUCanvas visualization.") from exc

    print("[INFO] Using MediaPipe Solutions FaceMesh backend.")

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        # Match render_mediapipe.py behavior: tracking mode across sequential frames.
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp, face_mesh, "facemesh"


def load_aucanvas_renderer():
    aucanvas_root = resolve_aucanvas_root()
    if not aucanvas_root.exists():
        raise FileNotFoundError(f"AUCanvas folder not found at {aucanvas_root}")
    root_str = str(aucanvas_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    try:
        from au_canvas.draw_utils import compute_active_muscle_names, draw_muscle_patch
        from au_canvas.paint_config import ALL_MUSCLE_PAIRS, AU_TO_MUSCLES
        from au_canvas.au_config import AU_INDEX
    except Exception as exc:
        raise ImportError(f"Failed importing AUCanvas modules: {exc}") from exc
    return draw_muscle_patch, compute_active_muscle_names, ALL_MUSCLE_PAIRS, AU_TO_MUSCLES, [str(v) for v in AU_INDEX]


def detect_aucanvas_faces_norm(
    mp,
    face_detector,
    detector_backend: str,
    frame: np.ndarray,
    frame_idx: int,
    fps: float,
) -> tuple[list[list[tuple[float, float, float]]], object]:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        result = face_detector.process(rgb)
        if not result or not result.multi_face_landmarks:
            return [], None
        out: list[list[tuple[float, float, float]]] = []
        for fl in result.multi_face_landmarks:
            face = [(float(p.x), float(p.y), float(p.z)) for p in fl.landmark]
            out.append(face)
        return out, result.multi_face_landmarks
    except Exception:
        return [], None


def norm_landmarks_to_pixel_points(face_norm_landmarks: list[tuple[float, float, float]], width: int, height: int) -> Optional[np.ndarray]:
    if not face_norm_landmarks:
        return None
    arr = np.asarray(face_norm_landmarks, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None
    x = np.clip(arr[:, 0], 0.0, 1.0) * float(max(1, width - 1))
    y = np.clip(arr[:, 1], 0.0, 1.0) * float(max(1, height - 1))
    pts = np.stack([x, y], axis=1).astype(np.float32)
    return pts


def aucanvas_prob_vector(au_values: dict[str, float], au_index_codes: list[str]) -> np.ndarray:
    probs = np.zeros(len(au_index_codes), dtype=np.float32)
    for idx, code in enumerate(au_index_codes):
        if not code.isdigit():
            continue
        key = f"AU{int(code):02d}"
        v = finite_float(au_values.get(key, 0.0))
        probs[idx] = 0.0 if np.isnan(v) else float(np.clip(v, 0.0, 1.0))
    return probs


def build_muscle_to_color_map(
    au_to_muscles: dict[str, list[str]],
    au_color_map: dict[str, tuple[int, int, int]],
    *,
    gray_non_plot_aus: bool = False,
    plot_au_labels: Optional[set[str]] = None,
    gray_color: tuple[int, int, int] = (70, 70, 70),
) -> dict[str, tuple[int, int, int]]:
    out: dict[str, tuple[int, int, int]] = {}
    for code, names in au_to_muscles.items():
        if not str(code).isdigit():
            continue
        au_key = f"AU{int(code):02d}"
        #if gray_non_plot_aus and plot_au_labels is not None and au_key not in plot_au_labels:
        #    color = gray_color
        #else:
        color = au_color_map.get(au_key)
        if color is None:
            continue
        for name in names:
            out[name] = color
    return out


def render_aucanvas_muscles_colored(
    frame: np.ndarray,
    faces_norm_landmarks: list[list[tuple[float, float, float]]],
    au_probs: np.ndarray,
    draw_muscle_patch,
    compute_active_muscle_names,
    all_muscle_pairs,
    muscle_color_map: dict[str, tuple[int, int, int]],
) -> np.ndarray:
    overlay = frame.copy()
    if not faces_norm_landmarks:
        return overlay
    active_names = compute_active_muscle_names(au_probs)
    print(active_names)

    if not active_names:
        return overlay
    for face in faces_norm_landmarks:
        for mpair in all_muscle_pairs:
            if mpair.name not in active_names:
                continue
            if len(mpair.upper) < 2 or len(mpair.lower) < 2:
                continue
            patch_color = muscle_color_map.get(mpair.name, mpair.color)
            overlay = draw_muscle_patch(
                overlay,
                face,
                upper_indices=mpair.upper,
                lower_indices=mpair.lower,
                color=patch_color,
                core_alpha=mpair.core_alpha,
                edge_alpha=mpair.edge_alpha,
                inner_width_px=int(mpair.inner_w),
                outer_width_px=int(mpair.outer_w),
                samples_per_seg=mpair.samples,
                feather_extra_px=mpair.feather,
                cut_upper_indices=mpair.upper_unfilled,
                cut_lower_indices=mpair.lower_unfilled,
                cut_type=mpair.cut_type,
                cut_feather_px=mpair.cut_feather_px,
                cut_dilate_px=mpair.cut_dilate_px,
                cut_use_catmull=mpair.cut_use_catmull,
                cut_samples_per_seg=mpair.cut_samples_per_seg,
            )
    return overlay


def resolve_existing_path(path: Path, label: str) -> Path:
    p = path.resolve()
    if p.exists():
        return p
    raise FileNotFoundError(f"{label} not found: {p}")


def render_au_regions_colored(frame: np.ndarray, lms: np.ndarray, au_values: dict[str, float], au_color_map: dict[str, tuple[int, int, int]], threshold: float = 0.05) -> list[str]:
    h, w = frame.shape[:2]
    active: list[str] = []
    base_color = (0, 90, 255)

    brow_l = pt(lms, 19)
    brow_r = pt(lms, 24)
    brow_inner_l = pt(lms, 21)
    brow_inner_r = pt(lms, 22)
    eye_l_outer = pt(lms, 36)
    eye_l_inner = pt(lms, 39)
    eye_r_inner = pt(lms, 42)
    eye_r_outer = pt(lms, 45)
    nose_l = pt(lms, 31)
    nose_r = pt(lms, 35)
    mouth_l = pt(lms, 48)
    mouth_r = pt(lms, 54)
    mouth_top = pt(lms, 51)
    mouth_bottom = pt(lms, 57)
    chin = pt(lms, 8)
    cheek_l = pt(lms, 3)
    cheek_r = pt(lms, 13)
    jaw_l = pt(lms, 5)
    jaw_r = pt(lms, 11)

    interocular = float(np.linalg.norm(eye_r_outer - eye_l_outer))
    mouth_width = float(np.linalg.norm(mouth_r - mouth_l))
    face_h = float(np.linalg.norm(chin - midpoint(brow_l, brow_r)))

    def strength(label: str) -> float:
        return float(au_values.get(label, 0.0))

    def alpha_for(v: float) -> float:
        return float(np.clip(0.10 + 0.18 * v, 0.12, 0.65))

    def add_poly(label: str, poly: np.ndarray):
        v = strength(label)
        if v < threshold:
            return
        c = au_color_map.get(label, base_color)
        mask = polygon_mask((h, w), poly)
        add_colored_mask(frame, mask, c, alpha_for(v))
        active.append(label)

    def add_ellipse(label: str, center: np.ndarray, axes: tuple[float, float], angle: float = 0.0):
        v = strength(label)
        if v < threshold:
            return
        c = au_color_map.get(label, base_color)
        mask = ellipse_mask((h, w), center, axes, angle)
        add_colored_mask(frame, mask, c, alpha_for(v))
        active.append(label)

    add_poly("AU01", np.array([brow_inner_l + [-0.10 * interocular, -0.12 * face_h], brow_inner_r + [0.10 * interocular, -0.12 * face_h], brow_inner_r + [0.04 * interocular, 0.05 * face_h], brow_inner_l + [-0.04 * interocular, 0.05 * face_h]]))
    add_poly("AU02", np.array([eye_l_outer + [-0.14 * interocular, -0.20 * face_h], brow_l + [0.02 * interocular, -0.10 * face_h], brow_l + [0.00 * interocular, 0.06 * face_h], eye_l_outer + [-0.10 * interocular, -0.02 * face_h]]))
    add_poly("AU02", np.array([brow_r + [0.00 * interocular, -0.10 * face_h], eye_r_outer + [0.14 * interocular, -0.20 * face_h], eye_r_outer + [0.10 * interocular, -0.02 * face_h], brow_r + [0.00 * interocular, 0.06 * face_h]]))
    add_poly("AU04", np.array([brow_inner_l + [-0.03 * interocular, -0.04 * face_h], brow_inner_r + [0.03 * interocular, -0.04 * face_h], eye_r_inner + [0.02 * interocular, 0.08 * face_h], eye_l_inner + [-0.02 * interocular, 0.08 * face_h]]))
    add_ellipse("AU05", midpoint(eye_l_outer, eye_l_inner), (0.10 * interocular, 0.07 * face_h), 0)
    add_ellipse("AU05", midpoint(eye_r_inner, eye_r_outer), (0.10 * interocular, 0.07 * face_h), 0)
    add_ellipse("AU06", midpoint(eye_l_outer, mouth_l) + [0.02 * interocular, -0.02 * face_h], (0.10 * interocular, 0.12 * face_h), -25)
    add_ellipse("AU06", midpoint(eye_r_outer, mouth_r) + [-0.02 * interocular, -0.02 * face_h], (0.10 * interocular, 0.12 * face_h), 25)
    add_ellipse("AU07", midpoint(eye_l_outer, eye_l_inner) + [0.0, 0.03 * face_h], (0.11 * interocular, 0.05 * face_h), 0)
    add_ellipse("AU07", midpoint(eye_r_inner, eye_r_outer) + [0.0, 0.03 * face_h], (0.11 * interocular, 0.05 * face_h), 0)
    add_poly("AU09", np.array([nose_l + [-0.03 * interocular, -0.02 * face_h], nose_r + [0.03 * interocular, -0.02 * face_h], nose_r + [0.06 * interocular, 0.10 * face_h], nose_l + [-0.06 * interocular, 0.10 * face_h]]))
    add_poly("AU10", np.array([nose_l + [-0.02 * interocular, 0.04 * face_h], nose_r + [0.02 * interocular, 0.04 * face_h], mouth_top + [0.12 * mouth_width, 0.00 * face_h], mouth_top + [-0.12 * mouth_width, 0.00 * face_h]]))
    add_poly("AU12", np.array([mouth_l, mouth_l + [-0.18 * mouth_width, -0.06 * face_h], cheek_l + [0.10 * mouth_width, -0.05 * face_h], cheek_l + [0.05 * mouth_width, 0.05 * face_h]]))
    add_poly("AU12", np.array([mouth_r, cheek_r + [-0.10 * mouth_width, -0.05 * face_h], cheek_r + [-0.05 * mouth_width, 0.05 * face_h], mouth_r + [0.18 * mouth_width, -0.06 * face_h]]))
    add_ellipse("AU14", midpoint(mouth_l, cheek_l) + [0.04 * mouth_width, 0], (0.06 * interocular, 0.07 * face_h), -20)
    add_ellipse("AU14", midpoint(mouth_r, cheek_r) + [-0.04 * mouth_width, 0], (0.06 * interocular, 0.07 * face_h), 20)
    add_poly("AU15", np.array([mouth_l + [-0.03 * mouth_width, 0], mouth_l + [0.04 * mouth_width, 0], jaw_l + [0.05 * mouth_width, -0.02 * face_h], jaw_l + [0.00 * mouth_width, -0.10 * face_h]]))
    add_poly("AU15", np.array([mouth_r + [-0.04 * mouth_width, 0], mouth_r + [0.03 * mouth_width, 0], jaw_r + [0.00 * mouth_width, -0.10 * face_h], jaw_r + [-0.05 * mouth_width, -0.02 * face_h]]))
    add_ellipse("AU17", midpoint(mouth_bottom, chin) + [0, -0.04 * face_h], (0.12 * interocular, 0.10 * face_h), 0)
    add_poly("AU20", np.array([mouth_l, cheek_l + [0.14 * mouth_width, -0.01 * face_h], cheek_l + [0.14 * mouth_width, 0.07 * face_h], mouth_l + [0.00 * mouth_width, 0.04 * face_h]]))
    add_poly("AU20", np.array([mouth_r, cheek_r + [-0.14 * mouth_width, -0.01 * face_h], cheek_r + [-0.14 * mouth_width, 0.07 * face_h], mouth_r + [0.00 * mouth_width, 0.04 * face_h]]))
    add_ellipse("AU23", midpoint(mouth_l, mouth_r), (0.23 * mouth_width, 0.05 * face_h), 0)
    add_ellipse("AU25", midpoint(mouth_top, mouth_bottom), (0.18 * mouth_width, 0.08 * face_h), 0)
    add_ellipse("AU26", midpoint(mouth_top, mouth_bottom) + [0, 0.03 * face_h], (0.20 * mouth_width, 0.12 * face_h), 0)
    add_ellipse("AU28", midpoint(mouth_top, mouth_bottom), (0.12 * mouth_width, 0.06 * face_h), 0)
    add_ellipse("AU45", midpoint(eye_l_outer, eye_l_inner), (0.11 * interocular, 0.04 * face_h), 0)
    add_ellipse("AU45", midpoint(eye_r_inner, eye_r_outer), (0.11 * interocular, 0.04 * face_h), 0)

    return sorted(set(active))


def read_frame_at_time(
    cap: cv2.VideoCapture,
    t_sec: float,
    sequential_warmup_frames: int = 5,
) -> tuple[np.ndarray, int, float]:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = int(round(t_sec * max(fps, 1e-6)))
    idx = max(0, min(idx, max(0, total - 1)))

    # Stabilize decode by seeking slightly earlier and stepping forward.
    # This is more reliable on compressed video than direct random-frame decode.
    warmup = max(0, int(sequential_warmup_frames))
    start_idx = max(0, idx - warmup)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    frame: Optional[np.ndarray] = None
    for frame_i in range(start_idx, idx + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(
                f"Could not read frame at t={t_sec:.3f}s "
                f"(target frame {idx}, failed at decoded frame {frame_i})."
            )

    if frame is None:
        raise RuntimeError(f"Could not read frame at t={t_sec:.3f}s (frame {idx}).")
    return frame, idx, fps


def read_frame_and_detect_at_time_sequential(
    cap: cv2.VideoCapture,
    mp,
    face_detector,
    detector_backend: str,
    t_sec: float,
) -> tuple[np.ndarray, int, float, list[list[tuple[float, float, float]]], object]:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = int(round(t_sec * max(fps, 1e-6)))
    idx = max(0, min(idx, max(0, total - 1)))

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    target_frame: Optional[np.ndarray] = None
    target_faces_norm: list[list[tuple[float, float, float]]] = []
    target_multi_face_landmarks = None

    for frame_i in range(0, idx + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(
                f"Could not sequentially decode frame {frame_i} while seeking target frame {idx}."
            )
        faces_norm, multi_face_landmarks = detect_aucanvas_faces_norm(
            mp,
            face_detector,
            detector_backend,
            frame,
            frame_i,
            fps,
        )
        if frame_i == idx:
            target_frame = frame
            target_faces_norm = faces_norm
            target_multi_face_landmarks = multi_face_landmarks

    if target_frame is None:
        raise RuntimeError(f"Could not read frame at t={t_sec:.3f}s (frame {idx}).")

    return target_frame, idx, fps, target_faces_norm, target_multi_face_landmarks


def save_image(path: Path, img_bgr: np.ndarray) -> None:
    ext = path.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        ok = cv2.imwrite(str(path), img_bgr)
        if not ok:
            raise RuntimeError(f"Failed writing image: {path}")
        return
    if ext in {".pdf", ".svg"}:
        import matplotlib.pyplot as plt

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(rgb)
        ax.axis("off")
        fig.savefig(path, dpi=100)
        plt.close(fig)
        return
    raise ValueError("Unsupported output extension. Use png/jpg/pdf/svg.")


def output_path_for_time(base_output: Path, time_sec: float, multi: bool) -> Path:
    if not multi:
        return base_output
    safe_t = f"{time_sec:.3f}".replace("-", "neg_").replace(".", "p")
    return base_output.with_name(f"{base_output.stem}__t{safe_t}s{base_output.suffix}")


def find_next_detected_face_frame(
    mp,
    face_detector,
    detector_backend: str,
    cap: cv2.VideoCapture,
    fps: float,
    start_frame_idx: int,
) -> Optional[tuple[int, float]]:
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    next_idx = int(start_frame_idx) + 1
    if total > 0 and next_idx >= total:
        return None

    original_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, next_idx))
    frame_idx = max(0, next_idx)

    found: Optional[tuple[int, float]] = None
    while True:
        if total > 0 and frame_idx >= total:
            break
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        faces_norm, _ = detect_aucanvas_faces_norm(
            mp,
            face_detector,
            detector_backend,
            frame,
            frame_idx,
            fps,
        )
        if faces_norm:
            t_sec = float(frame_idx) / max(float(fps), 1e-6)
            found = (frame_idx, t_sec)
            break
        frame_idx += 1

    cap.set(cv2.CAP_PROP_POS_FRAMES, original_pos)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract top two feature panels at one or more timestamps.")
    parser.add_argument("--time-sec", type=float, required=True, action="append", help="Repeat for multiple timestamps.")
    parser.add_argument("--output", type=Path, required=True, help="Output file (.png/.jpg/.pdf/.svg).")
    parser.add_argument("--video", type=Path, required=True, help="Input render video path.")
    parser.add_argument("--au-csv", type=Path, required=True)
    parser.add_argument("--au-threshold", type=float, default=0.05)
    parser.add_argument(
        "--only-plot-12",
        action="store_true",
        help="Only render the first 12 AUs from plot ordering.",
    )
    args = parser.parse_args()

    base_output_path = args.output.resolve()

    video_path = resolve_existing_path(args.video, "Video")
    au_csv = resolve_existing_path(args.au_csv, "AU CSV")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    mp, face_detector, detector_backend = init_mediapipe_face_landmarker()
    draw_muscle_patch, compute_active_muscle_names, all_muscle_pairs, au_to_muscles, au_index_codes = load_aucanvas_renderer()

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        mp_fps = fps

        au_df = pd.read_csv(au_csv)
        # AU CSV is generated on the input video timeline.
        au_lookup = build_row_lookup(au_df, render_fps=mp_fps)
        au_labels = build_au_labels_from_csv(au_csv)
        plot12_labels = set(au_labels[:12])
        allowed_au_labels = plot12_labels if args.only_plot_12 else set(au_labels)
        au_color_map = build_au_color_map(au_labels)
        muscle_color_map = build_muscle_to_color_map(
            au_to_muscles,
            au_color_map,
            gray_non_plot_aus=False,
            plot_au_labels=None,
        )
        active_to_plot = {
            "AU14", "AU06", "AU12", "AU20", "AU18", "AU10",
            "AU25", "AU17", "AU01", "AU04", "AU09", "AU07",
        }

        multi = len(args.time_sec) > 1
        for t_sec in args.time_sec:
            try:
                face_detector.close()
            except Exception:
                pass
            mp, face_detector, detector_backend = init_mediapipe_face_landmarker()

            frame, frame_idx, fps, faces_norm, multi_face_landmarks = read_frame_and_detect_at_time_sequential(
                cap,
                mp,
                face_detector,
                detector_backend,
                t_sec,
            )
            h, w = frame.shape[:2]
            mp_frame, mp_frame_idx, mp_fps = frame, frame_idx, fps

            lms = norm_landmarks_to_pixel_points(faces_norm[0], width=w, height=h) if faces_norm else None
            landmarks_frame = new_panel_base(frame)
            aus_frame = new_panel_base(frame)
            draw_title(landmarks_frame, "Landmarks")
            draw_title(aus_frame, "Action Units (Colored)")
            au_row = au_lookup.get(mp_frame_idx, {})

            if lms is None:
                draw_no_face_mode(landmarks_frame)
                draw_no_face_mode(aus_frame)
                mp_face_detected = au_row.get("mp_face_detected", None)
                no_face_reason = "no_face_returned_by_detector_or_detector_exception"
                if faces_norm and lms is None:
                    no_face_reason = "landmarks_returned_but_invalid_shape_for_pixel_conversion"
                print(
                    f"[WARN] No landmarks at time={t_sec:.3f}s mp_frame={mp_frame_idx} "
                    f"(backend={detector_backend}, raw_aus.mp_face_detected={mp_face_detected}, "
                    f"reason={no_face_reason})"
                )
                next_face = find_next_detected_face_frame(
                    mp,
                    face_detector,
                    detector_backend,
                    cap,
                    mp_fps,
                    mp_frame_idx,
                )
                if next_face is None:
                    print(
                        f"[INFO] No later face-detected frame found after frame {mp_frame_idx}."
                    )
                else:
                    next_frame_idx, next_t_sec = next_face
                    print(
                        f"[INFO] Next face-detected frame: frame={next_frame_idx} "
                        f"time={next_t_sec:.3f}s (after requested frame {mp_frame_idx})."
                    )
            else:
                draw_landmarks_render_style(
                    landmarks_frame,
                    multi_face_landmarks,
                )

                au_values = collect_au_values(au_row)
                au_values = {k: v for k, v in au_values.items() if k in allowed_au_labels}
                au_probs = aucanvas_prob_vector(au_values, au_index_codes)
                aus_frame = render_aucanvas_muscles_colored(
                    aus_frame,
                    faces_norm,
                    au_probs,
                    draw_muscle_patch,
                    compute_active_muscle_names,
                    all_muscle_pairs,
                    muscle_color_map,
                )
                active = [k for k, v in au_values.items() if v >= args.au_threshold]
                active.sort(key=lambda k: au_values.get(k, 0.0), reverse=True)

                print(
                    f"[FAU] time={t_sec:.3f}s frame={frame_idx} mp_frame={mp_frame_idx} "
                    f"active_FAUs={active}"
                )


                if active:
                    cv2.putText(
                        aus_frame,
                        "Active: " + ", ".join(active[:8]),
                        (16, h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (40, 40, 40),
                        1,
                    )
                else:
                    cv2.putText(aus_frame, "No AU above threshold", (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 40, 40), 1)

            top_two = np.hstack([landmarks_frame, aus_frame])
            output_path = output_path_for_time(base_output_path, t_sec, multi)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            save_image(output_path, top_two)
            print(f"[OK] Saved: {output_path}")
            print(f"[INFO] time={t_sec:.3f}s frame={frame_idx} render_fps={fps:.6f} mediapipe_frame={mp_frame_idx}")

            timeseries_plot_name = output_path.with_name(f"{output_path.stem}__line_plot.pdf")
            full_plot_name = output_path.with_name(f"{output_path.stem}__full_plot.pdf")
            legend_output = output_path.with_name(f"{output_path.stem}__legend.pdf")

            save_au_timeseries_plot(
                    au_lookup=au_lookup,
                    center_time=t_sec,
                    fps=mp_fps,
                    output_path=timeseries_plot_name,
                    active_aus=active_to_plot,
                    au_color_map=au_color_map,
                    window_sec=5.0,  # or args.plot_window_sec if you added it
                )

            print(f"[OK] Saved plot: {output_path}")

        save_au_timeseries_full_video(
                    au_lookup=au_lookup,
                    fps=mp_fps,
                    output_path=full_plot_name,
                    active_aus=active_to_plot,
                    au_color_map=au_color_map,
                )

        save_au_legend(
            active_aus=active_to_plot,
            au_color_map=au_color_map,
            output_path=legend_output,
        )

    finally:
        cap.release()
        try:
            face_detector.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
