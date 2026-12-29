
from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    from scipy.stats import pearsonr, t as student_t
except ModuleNotFoundError:
    pearsonr = None
    student_t = None

AU_COLUMNS = [
    "AU01",
    "AU02",
    "AU04",
    "AU05",
    "AU06",
    "AU07",
    "AU09",
    "AU10",
    "AU11",
    "AU12",
    "AU13",
    "AU14",
    "AU15",
    "AU16",
    "AU17",
    "AU18",
    "AU19",
    "AU20",
    "AU22",
    "AU23",
    "AU24",
    "AU25",
    "AU26",
    "AU27",
    "AU32",
    "AU38",
    "AU39",
]


# =========================
# User-configurable globals
# =========================
CSV_FOLDER = "clean/behavior_analysis/FAUs"
#OUTPUT_DIR = "madrs_cluster_proportion_scatter_output"
OUTPUT_DIR = "clean/behavior_analysis/preprocessed/madrs_cluster_proportion_scatter_output"

N_PCA_COMPONENTS = 2
K_CLUSTERS = 3
RANDOM_STATE = 42
KMEANS_N_INIT = 50
ANNOTATE_DATES = False
CLUSTER_COLORS = ["#7DB0AD", "#8ED995", "#5F406A", "#9467bd", "#d62728", "#8c564b"]
DBSCAN_MIN_SAMPLES = 30
DBSCAN_EPS = None
MADRS_SCATTER_ALPHA = 0.75
PC_SCATTER_ALPHA = 0.1
DATE_CUTOFF = pd.Timestamp(_private_text("{{PRIVATE_VALUE_021}}"))
EXCLUDED_VISIT_DATES = {pd.Timestamp(_private_text("{{PRIVATE_VALUE_005}}")).date()}

font = {"family": "Arial", "size": 5}
plt.rc("font", **font)
plt.rcParams["axes.unicode_minus"] = False
plt.rc("axes", linewidth=0.5)
plt.rc("xtick", labelsize=5)
plt.rc("ytick", labelsize=5)
plt.rc("xtick.major", size=2.0, width=0.4)
plt.rc("ytick.major", size=2.0, width=0.4)


def _load_clinical_scores_by_date(folder_path: str) -> dict:
    clinical_file = os.path.join(folder_path, "clinical_scores.csv")
    if not os.path.exists(clinical_file):
        raise FileNotFoundError(f"Missing clinical file: {clinical_file}")

    clinical_df = pd.read_csv(clinical_file)
    lower_to_actual = {c.lower(): c for c in clinical_df.columns}

    if "date" not in lower_to_actual or "madrs" not in lower_to_actual:
        raise ValueError(
            "clinical_scores.csv must contain columns 'date' and 'madrs' (case-insensitive)."
        )

    date_col = lower_to_actual["date"]
    madrs_col = lower_to_actual["madrs"]

    clinical_df = clinical_df[[date_col, madrs_col]].copy()
    clinical_df[date_col] = clinical_df[date_col].astype(str).str.strip()
    clinical_df[madrs_col] = pd.to_numeric(clinical_df[madrs_col], errors="coerce")
    clinical_df = clinical_df.dropna(subset=[date_col, madrs_col])

    date_to_madrs = dict(zip(clinical_df[date_col], clinical_df[madrs_col]))
    print(f"Loaded clinical scores from {clinical_file}: {len(date_to_madrs)} date labels")
    return date_to_madrs


def _match_date_from_filename(filename: str, known_dates: list[str]) -> str | None:
    hits = [d for d in known_dates if d and d in filename]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        hits.sort(key=len, reverse=True)
        return hits[0]
    return None


def load_frame_level_aus_with_date_madrs(folder_path: str) -> pd.DataFrame:
    csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    if not csv_files:
        raise ValueError(f"No CSV files found in: {folder_path}")

    date_to_madrs = _load_clinical_scores_by_date(folder_path)
    known_dates = sorted(date_to_madrs.keys(), key=len, reverse=True)

    frames = []
    skipped_no_face = 0
    skipped_no_au = 0
    skipped_no_date_match = 0

    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        if filename == "clinical_scores.csv":
            continue

        df = pd.read_csv(csv_file)

        if "mp_face_detected" in df.columns:
            df_filtered = df[df["mp_face_detected"] == 1].copy()
        elif "mp_Face_detected" in df.columns:
            df_filtered = df[df["mp_Face_detected"] == 1].copy()
        else:
            skipped_no_face += 1
            print(f"Warning: {filename} missing mp_face_detected/mp_Face_detected; skipping")
            continue

        if df_filtered.empty:
            skipped_no_face += 1
            print(f"Warning: {filename} has no rows with face detected=1, skipping")
            continue

        if not all(col in df_filtered.columns for col in AU_COLUMNS):
            missing = [c for c in AU_COLUMNS if c not in df_filtered.columns]
            skipped_no_au += 1
            print(f"Warning: {filename} missing AU columns ({missing}); skipping")
            continue

        matched_date = _match_date_from_filename(filename, known_dates)
        if matched_date is None:
            skipped_no_date_match += 1
            print(f"Warning: no clinical date match found in filename: {filename}; skipping")
            continue

        madrs_val = date_to_madrs.get(matched_date, np.nan)
        if pd.isna(madrs_val):
            skipped_no_date_match += 1
            print(f"Warning: matched date {matched_date} has NaN MADRS; skipping {filename}")
            continue

        au_df = df_filtered[AU_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        out_df = au_df.copy()
        out_df["source_file"] = filename
        out_df["source_row"] = df_filtered.index.astype(int)
        out_df["date"] = str(matched_date)
        out_df["MADRS"] = float(madrs_val)
        frames.append(out_df)

        print(f"Loaded {filename}: {len(out_df)} frame rows -> date {matched_date}, MADRS={madrs_val}")

    if not frames:
        raise ValueError("No valid frame-level rows after filtering and date/MADRS matching.")

    frame_df = pd.concat(frames, axis=0, ignore_index=True)
    print(f"\nTotal frame rows: {len(frame_df)}")
    print(f"Skipped files - no face/no face column: {skipped_no_face}")
    print(f"Skipped files - missing AU columns: {skipped_no_au}")
    print(f"Skipped files - no date/MADRS match: {skipped_no_date_match}")
    return frame_df


def _count_non_noise_clusters(labels: np.ndarray) -> int:
    return int(len(set(labels.tolist()) - {-1}))


def _remap_dbscan_labels_to_top_k(labels: np.ndarray, k_clusters: int) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    kept = [c for c in np.unique(labels) if c != -1]
    kept_sorted = sorted(kept, key=lambda c: int(np.sum(labels == c)), reverse=True)
    kept_sorted = kept_sorted[:k_clusters]

    mapping = {orig: new for new, orig in enumerate(kept_sorted)}
    remapped = np.full(labels.shape, -1, dtype=int)
    for orig, new in mapping.items():
        remapped[labels == orig] = new
    return remapped


def _fit_dbscan_target_clusters(X_pca: np.ndarray, min_samples: int, target_clusters: int, eps_override):
    if eps_override is not None:
        model = DBSCAN(eps=float(eps_override), min_samples=int(min_samples))
        labels = model.fit_predict(X_pca).astype(int)
        return model, labels, float(eps_override)

    n_neighbors = max(2, int(min_samples))
    nbrs = NearestNeighbors(n_neighbors=n_neighbors)
    nbrs.fit(X_pca)
    distances, _ = nbrs.kneighbors(X_pca)
    kth_dist = np.sort(distances[:, -1])

    quantiles = np.linspace(0.5, 0.995, 60)
    eps_grid = np.unique(np.quantile(kth_dist, quantiles))

    best_labels = None
    best_model = None
    best_eps = None
    best_score = None

    for eps in eps_grid:
        model = DBSCAN(eps=float(eps), min_samples=int(min_samples))
        labels = model.fit_predict(X_pca).astype(int)
        n_clusters = _count_non_noise_clusters(labels)
        assigned = float(np.mean(labels != -1))
        gap = abs(n_clusters - int(target_clusters))
        score = (gap, -assigned)

        if (best_score is None) or (score < best_score):
            best_score = score
            best_labels = labels
            best_model = model
            best_eps = float(eps)

        if n_clusters == int(target_clusters) and assigned >= 0.6:
            best_labels = labels
            best_model = model
            best_eps = float(eps)
            break

    return best_model, best_labels, best_eps


def fit_global_pca_and_cluster(
    frame_df: pd.DataFrame,
    n_pca_components: int,
    k_clusters: int,
    clustering_method: str,
    dbscan_min_samples: int,
    dbscan_eps,
):
    X = frame_df[AU_COLUMNS].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=n_pca_components, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    method = str(clustering_method).lower().strip()
    model = None
    cluster_ids = None
    selected_eps = None

    if method == "kmeans":
        model = KMeans(n_clusters=k_clusters, random_state=RANDOM_STATE, n_init=KMEANS_N_INIT)
        cluster_ids = model.fit_predict(X_pca).astype(int)
    elif method == "dbscan":
        model, raw_labels, selected_eps = _fit_dbscan_target_clusters(
            X_pca=X_pca,
            min_samples=int(dbscan_min_samples),
            target_clusters=int(k_clusters),
            eps_override=dbscan_eps,
        )
        cluster_ids = _remap_dbscan_labels_to_top_k(raw_labels, k_clusters=int(k_clusters))
    else:
        raise ValueError(f"Unsupported clustering method: {clustering_method}")

    out_df = frame_df.copy()
    out_df["pc1"] = X_pca[:, 0]
    out_df["pc2"] = X_pca[:, 1]
    out_df["cluster"] = cluster_ids.astype(int)

    print(f"\nPCA explained variance ratio: {pca.explained_variance_ratio_}")
    if method == "kmeans":
        print(f"KMeans inertia: {model.inertia_:.4f}")
    else:
        n_clusters_found = _count_non_noise_clusters(cluster_ids)
        clustered_fraction = float(np.mean(cluster_ids >= 0))
        print(
            f"DBSCAN selected eps={selected_eps:.6f}, min_samples={int(dbscan_min_samples)}, "
            f"clusters_kept={n_clusters_found}, clustered_fraction={clustered_fraction:.3f}"
        )
    return out_df, pca, model, selected_eps


def aggregate_date_cluster_proportions(frame_cluster_df: pd.DataFrame, k_clusters: int) -> pd.DataFrame:
    clustered_only = frame_cluster_df[frame_cluster_df["cluster"] >= 0].copy()
    if clustered_only.empty:
        raise ValueError("No non-noise frames available to compute cluster proportions.")

    grp = clustered_only.groupby(["date", "cluster"]).size().rename("n_cluster_frames").reset_index()
    totals = clustered_only.groupby("date").size().rename("n_frames_total").reset_index()

    wide = grp.pivot(index="date", columns="cluster", values="n_cluster_frames").fillna(0.0)
    for c in range(k_clusters):
        if c not in wide.columns:
            wide[c] = 0.0
    wide = wide[sorted(wide.columns)]
    wide = wide.reset_index()

    date_df = wide.merge(totals, on="date", how="left")
    date_df["n_frames_total"] = pd.to_numeric(date_df["n_frames_total"], errors="coerce").fillna(0).astype(int)

    prop_cols = []
    for c in range(k_clusters):
        count_col = c
        prop_col = f"p_cluster_{c}"
        prop_cols.append(prop_col)
        date_df[prop_col] = np.where(
            date_df["n_frames_total"] > 0,
            pd.to_numeric(date_df[count_col], errors="coerce").fillna(0.0) / date_df["n_frames_total"],
            0.0,
        )

    madrs_by_date = frame_cluster_df.groupby("date", as_index=False)["MADRS"].mean()
    date_df = date_df.merge(madrs_by_date, on="date", how="left")
    date_df["unit_id"] = date_df["date"].astype(str)

    keep_cols = ["unit_id", "date", "MADRS", "n_frames_total"] + prop_cols
    date_df = date_df[keep_cols].sort_values("date").reset_index(drop=True)

    print(f"\nDate-level units: {len(date_df)}")
    print(f"MADRS-labeled date units: {date_df['MADRS'].notna().sum()}")
    return date_df


def build_long_plot_df(date_df: pd.DataFrame, k_clusters: int) -> pd.DataFrame:
    prop_cols = [f"p_cluster_{c}" for c in range(k_clusters)]
    long_df = date_df.melt(
        id_vars=["unit_id", "date", "MADRS", "n_frames_total"],
        value_vars=prop_cols,
        var_name="cluster_col",
        value_name="cluster_proportion",
    )
    long_df["cluster_idx"] = long_df["cluster_col"].str.replace("p_cluster_", "", regex=False).astype(int)
    long_df["cluster_label"] = (long_df["cluster_idx"] + 1).astype(int)
    long_df["cluster_proportion"] = pd.to_numeric(long_df["cluster_proportion"], errors="coerce")
    long_df["MADRS"] = pd.to_numeric(long_df["MADRS"], errors="coerce")
    long_df = long_df.dropna(subset=["cluster_proportion", "MADRS"]).reset_index(drop=True)
    return long_df


def _safe_pearsonr(x: np.ndarray, y: np.ndarray):
    if len(x) < 2 or np.std(x) <= 0 or np.std(y) <= 0:
        return np.nan, np.nan

    if pearsonr is not None:
        r_val, p_val = pearsonr(x, y)
        return float(r_val), float(p_val)

    r_val = float(np.corrcoef(x, y)[0, 1])
    return r_val, np.nan


def _linear_fit_ci95(x: np.ndarray, y: np.ndarray, x_line: np.ndarray):
    if len(x) < 3 or np.std(x) <= 0:
        return None, None, None

    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x_line + intercept

    y_pred_at_x = slope * x + intercept
    resid = y - y_pred_at_x
    n = len(x)
    dof = n - 2
    if dof <= 0:
        return y_hat, None, None

    sse = float(np.sum(resid ** 2))
    s_err = float(np.sqrt(sse / dof))

    x_mean = float(np.mean(x))
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 0:
        return y_hat, None, None

    if student_t is not None:
        tcrit = float(student_t.ppf(0.975, dof))
    else:
        tcrit = 1.96

    se_mean = s_err * np.sqrt((1.0 / n) + ((x_line - x_mean) ** 2) / sxx)
    margin = tcrit * se_mean
    ci_low = y_hat - margin
    ci_high = y_hat + margin
    return y_hat, ci_low, ci_high


def _cluster_colors_by_pc2(frame_cluster_df: pd.DataFrame, k_clusters: int) -> dict:
    order = (
        frame_cluster_df[frame_cluster_df["cluster"] >= 0]
        .groupby("cluster")["pc2"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    position_colors = ["#7DB0AD", "#8ED995", "#5F406A"]
    return {
        cluster: position_colors[rank] if rank < len(position_colors) else CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)]
        for rank, cluster in enumerate(order[:k_clusters])
    }


def _draw_madrs_cluster_proportion_ax(
    ax, long_df: pd.DataFrame, k_clusters: int, annotate_dates: bool, color_by_cluster=None
):
    stats_rows = []
    for c in range(k_clusters):
        sub = long_df[long_df["cluster_idx"] == c].copy()
        if sub.empty:
            continue

        x = sub["cluster_proportion"].to_numpy(dtype=float)
        y = sub["MADRS"].to_numpy(dtype=float)
        color = (color_by_cluster or {}).get(c, CLUSTER_COLORS[c % len(CLUSTER_COLORS)])

        r_val, p_val = _safe_pearsonr(x, y)
        p_str = f"{p_val:.3f}" if not np.isnan(p_val) else "nan"
        r_str = f"{r_val:.3f}" if not np.isnan(r_val) else "nan"

        legend_label = f"Cluster {c + 1} (r={r_str}, p={p_str})"
        ax.scatter(
            x,
            y,
            s=22,
            alpha=MADRS_SCATTER_ALPHA,
            color=color,
            edgecolors="none",
            linewidths=0.0,
            label=legend_label,
        )

        if len(x) >= 2 and np.std(x) > 0:
            x_line = np.linspace(float(np.min(x)), float(np.max(x)), 200)
            y_line, ci_low, ci_high = _linear_fit_ci95(x, y, x_line)
            if y_line is None:
                slope, intercept = np.polyfit(x, y, 1)
                y_line = slope * x_line + intercept
            ax.plot(x_line, y_line, color=color, linewidth=1.0, alpha=0.95)
            if ci_low is not None and ci_high is not None:
                ax.fill_between(x_line, ci_low, ci_high, color=color, alpha=0.18, linewidth=0)

        if annotate_dates:
            for _, row in sub.iterrows():
                ax.annotate(str(row["date"]), (row["cluster_proportion"], row["MADRS"]), fontsize=7, alpha=0.65)

        stats_rows.append(
            {
                "cluster": int(c + 1),
                "n_points": int(len(sub)),
                "pearson_r": r_val,
                "pearson_p": p_val,
            }
        )

    ax.set_xlabel("Cluster Proportion (Time Spent in Cluster)", fontsize=9)
    ax.set_ylabel("MADRS", fontsize=9)
    ax.set_title("MADRS vs Cluster Proportion", fontsize=9)
    y_max = float(np.nanmax(long_df["MADRS"].to_numpy(dtype=float)))
    upper = max(1.0, y_max * 1.05)
    ax.set_ylim(bottom=-0.5, top=upper)
    ax.grid(False)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(loc="best", fontsize=6, title_fontsize=6)
    ax.margins(x=0.02, y=0.02)
    return stats_rows


def plot_madrs_vs_cluster_proportion(
    long_df: pd.DataFrame, output_dir: str, k_clusters: int, annotate_dates: bool, color_by_cluster=None
):
    if long_df.empty:
        raise ValueError("No rows available for plotting after filtering.")

    fig, ax = plt.subplots(figsize=(2.6, 2.4))
    stats_rows = _draw_madrs_cluster_proportion_ax(
        ax=ax, long_df=long_df, k_clusters=k_clusters, annotate_dates=annotate_dates,
        color_by_cluster=color_by_cluster,
    )
    fig.tight_layout()
    plot_path = os.path.join(output_dir, "madrs_vs_cluster_proportion_scatter.pdf")
    png_path = os.path.join(output_dir, "madrs_vs_cluster_proportion_scatter.png")
    fig.savefig(plot_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    stats_df = pd.DataFrame(stats_rows)
    stats_path = os.path.join(output_dir, "madrs_cluster_correlation_stats.csv")
    stats_df.to_csv(stats_path, index=False)

    print(f"Saved plot: {plot_path}")
    print(f"Saved plot: {png_path}")
    print(f"Saved correlation stats: {stats_path}")
    return plot_path, stats_path


def _draw_pc_scatter_by_cluster_ax(
    ax, frame_cluster_df: pd.DataFrame, k_clusters: int, explained_variance=None, color_by_cluster=None
):
    color_by_cluster = color_by_cluster or _cluster_colors_by_pc2(frame_cluster_df, k_clusters)

    for c in range(k_clusters):
        sub = frame_cluster_df[frame_cluster_df["cluster"] == c]
        if sub.empty:
            continue
        color = color_by_cluster.get(c, CLUSTER_COLORS[c % len(CLUSTER_COLORS)])
        ax.scatter(
            sub["pc1"].to_numpy(dtype=float),
            sub["pc2"].to_numpy(dtype=float),
            s=1.5,
            alpha=0.6,
            color=color,
            edgecolors="none",
            label=f"Cluster {c + 1}",
        )

    noise = frame_cluster_df[frame_cluster_df["cluster"] < 0]
    if not noise.empty:
        ax.scatter(
            noise["pc1"].to_numpy(dtype=float),
            noise["pc2"].to_numpy(dtype=float),
            s=1.5,
            alpha=0.4,
            color="#999999",
            edgecolors="none",
            label="Noise",
        )

    if explained_variance is None:
        xlabel, ylabel = "PC1", "PC2"
    else:
        xlabel = f"PC1 ({explained_variance[0] * 100:.1f}% var)"
        ylabel = f"PC2 ({explained_variance[1] * 100:.1f}% var)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"K-means clustering (k={k_clusters}) on PCA of FAU features")
    ax.grid(False)
    ax.legend(loc="best", title="Cluster")
    ax.margins(x=0.02, y=0.02)


def plot_pc_scatter_by_cluster(
    frame_cluster_df: pd.DataFrame, output_dir: str, k_clusters: int, explained_variance=None,
    color_by_cluster=None,
):
    if frame_cluster_df.empty:
        raise ValueError("No frame-level rows available for PC scatter plotting.")

    fig, ax = plt.subplots(figsize=(6, 6))
    _draw_pc_scatter_by_cluster_ax(
        ax=ax,
        frame_cluster_df=frame_cluster_df,
        k_clusters=k_clusters,
        explained_variance=explained_variance,
        color_by_cluster=color_by_cluster,
    )
    fig.tight_layout()

    pc_plot_path = os.path.join(output_dir, "pc1_pc2_scatter_by_cluster.png")
    fig.savefig(pc_plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved PC scatter: {pc_plot_path}")
    return pc_plot_path


def plot_combined_condensed_figure(
    long_df: pd.DataFrame,
    frame_cluster_df: pd.DataFrame,
    output_dir: str,
    k_clusters: int,
    annotate_dates: bool,
    color_by_cluster=None,
):
    if long_df.empty or frame_cluster_df.empty:
        raise ValueError("Need both long_df and frame_cluster_df to build combined figure.")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13, 5.2),
        constrained_layout=True,
        gridspec_kw={"wspace": 0.14},
    )
    _draw_madrs_cluster_proportion_ax(
        ax=ax1, long_df=long_df, k_clusters=k_clusters, annotate_dates=annotate_dates,
        color_by_cluster=color_by_cluster,
    )
    _draw_pc_scatter_by_cluster_ax(
        ax=ax2, frame_cluster_df=frame_cluster_df, k_clusters=k_clusters,
        color_by_cluster=color_by_cluster,
    )

    combined_path = os.path.join(output_dir, "combined_cluster_condensed.pdf")
    fig.savefig(combined_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined figure: {combined_path}")
    return combined_path


def parse_args():
    parser = argparse.ArgumentParser(description="Plot MADRS vs per-date cluster proportions.")
    parser.add_argument("--csv-folder", type=str, default=CSV_FOLDER)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--clustering-method", type=str, default="kmeans", choices=["kmeans", "dbscan"])
    parser.add_argument("--also-dbscan", action="store_true", help="If set with kmeans, also run DBSCAN outputs.")
    parser.add_argument("--k-clusters", type=int, default=K_CLUSTERS)
    parser.add_argument("--n-pca-components", type=int, default=N_PCA_COMPONENTS)
    parser.add_argument("--dbscan-min-samples", type=int, default=DBSCAN_MIN_SAMPLES)
    parser.add_argument("--dbscan-eps", type=float, default=DBSCAN_EPS)
    parser.add_argument("--annotate-dates", action="store_true", default=ANNOTATE_DATES)
    return parser.parse_args()


def run_and_save_outputs(
    frame_df: pd.DataFrame,
    output_dir: str,
    clustering_method: str,
    k_clusters: int,
    n_pca_components: int,
    dbscan_min_samples: int,
    dbscan_eps,
    annotate_dates: bool,
    csv_folder: str,
):
    os.makedirs(output_dir, exist_ok=True)

    frame_cluster_df, pca, cluster_model, selected_eps = fit_global_pca_and_cluster(
        frame_df=frame_df,
        n_pca_components=n_pca_components,
        k_clusters=k_clusters,
        clustering_method=clustering_method,
        dbscan_min_samples=dbscan_min_samples,
        dbscan_eps=dbscan_eps,
    )

    date_df = aggregate_date_cluster_proportions(frame_cluster_df, k_clusters=k_clusters)
    long_df = build_long_plot_df(date_df, k_clusters=k_clusters)
    color_by_cluster = _cluster_colors_by_pc2(frame_cluster_df, k_clusters)
    plot_path, stats_path = plot_madrs_vs_cluster_proportion(
        long_df=long_df,
        output_dir=output_dir,
        k_clusters=k_clusters,
        annotate_dates=annotate_dates,
        color_by_cluster=color_by_cluster,
    )
    pc_plot_path = plot_pc_scatter_by_cluster(
        frame_cluster_df=frame_cluster_df,
        output_dir=output_dir,
        k_clusters=k_clusters,
        explained_variance=pca.explained_variance_ratio_,
        color_by_cluster=color_by_cluster,
    )
    combined_plot_path = plot_combined_condensed_figure(
        long_df=long_df,
        frame_cluster_df=frame_cluster_df,
        output_dir=output_dir,
        k_clusters=k_clusters,
        annotate_dates=annotate_dates,
        color_by_cluster=color_by_cluster,
    )

    date_units_path = os.path.join(output_dir, "date_cluster_proportions.csv")
    long_points_path = os.path.join(output_dir, "date_cluster_proportions_long_for_plot.csv")
    config_path = os.path.join(output_dir, "run_config.json")

    date_df.to_csv(date_units_path, index=False)
    long_df.to_csv(long_points_path, index=False)

    config = {
        "csv_folder": csv_folder,
        "output_dir": output_dir,
        "k_clusters": int(k_clusters),
        "n_pca_components": int(n_pca_components),
        "clustering_method": str(clustering_method),
        "annotate_dates": bool(annotate_dates),
        "random_state": RANDOM_STATE,
        "kmeans_n_init": KMEANS_N_INIT if str(clustering_method) == "kmeans" else None,
        "dbscan_min_samples": int(dbscan_min_samples) if str(clustering_method) == "dbscan" else None,
        "dbscan_eps_used": float(selected_eps) if selected_eps is not None else None,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "kmeans_inertia": float(cluster_model.inertia_) if str(clustering_method) == "kmeans" else None,
        "plot_path": plot_path,
        "stats_path": stats_path,
        "pc_scatter_path": pc_plot_path,
        "combined_plot_path": combined_plot_path,
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"Saved date-level proportions: {date_units_path}")
    print(f"Saved long-form plot data: {long_points_path}")
    print(f"Saved run config: {config_path}")


def main():
    args = parse_args()

    if not args.csv_folder:
        raise ValueError("Provide --csv-folder or set CSV_FOLDER at top of script.")

    frame_df = load_frame_level_aus_with_date_madrs(args.csv_folder)
    frame_df["date_timestamp"] = pd.to_datetime(frame_df["date"], errors="coerce")
    within_cutoff = frame_df["date_timestamp"] <= DATE_CUTOFF
    excluded_visit = frame_df["date_timestamp"].dt.date.isin(EXCLUDED_VISIT_DATES)
    frame_df = frame_df[within_cutoff & ~excluded_visit].drop(columns="date_timestamp").copy()
    if frame_df.empty:
        raise ValueError(f"No frame-level rows found on or before {DATE_CUTOFF.date()}.")
    print(f"Applying date cutoff {DATE_CUTOFF.date()} (inclusive), excluding {sorted(EXCLUDED_VISIT_DATES)}: {len(frame_df)} frame rows remain")

    run_and_save_outputs(
        frame_df=frame_df,
        output_dir=args.output_dir,
        clustering_method=args.clustering_method,
        k_clusters=args.k_clusters,
        n_pca_components=args.n_pca_components,
        dbscan_min_samples=args.dbscan_min_samples,
        dbscan_eps=args.dbscan_eps,
        annotate_dates=args.annotate_dates,
        csv_folder=args.csv_folder,
    )

    if args.also_dbscan and str(args.clustering_method) == "kmeans":
        dbscan_out_dir = os.path.join(args.output_dir, "dbscan")
        print(f"\nRunning additional DBSCAN output set in: {dbscan_out_dir}")
        run_and_save_outputs(
            frame_df=frame_df,
            output_dir=dbscan_out_dir,
            clustering_method="dbscan",
            k_clusters=args.k_clusters,
            n_pca_components=args.n_pca_components,
            dbscan_min_samples=args.dbscan_min_samples,
            dbscan_eps=args.dbscan_eps,
            annotate_dates=args.annotate_dates,
            csv_folder=args.csv_folder,
        )


if __name__ == "__main__":
    main()
