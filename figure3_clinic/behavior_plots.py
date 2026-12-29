"""Plot saved FAU PCA coordinates and visit proportions; no model fitting."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, t as student_t
CLUSTER_COLORS = ["#7DB0AD", "#8ED995", "#5F406A"]
MADRS_SCATTER_ALPHA = 0.75
from matplotlib.font_manager import fontManager
font = {"family": "Arial" if any(f.name == "Arial" for f in fontManager.ttflist) else "DejaVu Sans", "size": 5}
plt.rc("font", **font)
plt.rcParams["axes.unicode_minus"] = False
plt.rc("axes", linewidth=0.5)
plt.rc("xtick", labelsize=5)
plt.rc("ytick", labelsize=5)
plt.rc("xtick.major", size=2.0, width=0.4)
plt.rc("ytick.major", size=2.0, width=0.4)

def aggregate_date_cluster_proportions(frame_cluster_df: pd.DataFrame, k_clusters: int) -> pd.DataFrame:
    clustered_only = frame_cluster_df[frame_cluster_df['cluster'] >= 0].copy()
    if clustered_only.empty:
        raise ValueError('No non-noise frames available to compute cluster proportions.')
    grp = clustered_only.groupby(['date', 'cluster']).size().rename('n_cluster_frames').reset_index()
    totals = clustered_only.groupby('date').size().rename('n_frames_total').reset_index()
    wide = grp.pivot(index='date', columns='cluster', values='n_cluster_frames').fillna(0.0)
    for c in range(k_clusters):
        if c not in wide.columns:
            wide[c] = 0.0
    wide = wide[sorted(wide.columns)]
    wide = wide.reset_index()
    date_df = wide.merge(totals, on='date', how='left')
    date_df['n_frames_total'] = pd.to_numeric(date_df['n_frames_total'], errors='coerce').fillna(0).astype(int)
    prop_cols = []
    for c in range(k_clusters):
        count_col = c
        prop_col = f'p_cluster_{c}'
        prop_cols.append(prop_col)
        date_df[prop_col] = np.where(date_df['n_frames_total'] > 0, pd.to_numeric(date_df[count_col], errors='coerce').fillna(0.0) / date_df['n_frames_total'], 0.0)
    madrs_by_date = frame_cluster_df.groupby('date', as_index=False)['MADRS'].mean()
    date_df = date_df.merge(madrs_by_date, on='date', how='left')
    date_df['unit_id'] = date_df['date'].astype(str)
    keep_cols = ['unit_id', 'date', 'MADRS', 'n_frames_total'] + prop_cols
    date_df = date_df[keep_cols].sort_values('date').reset_index(drop=True)
    print(f'\nDate-level units: {len(date_df)}')
    print(f"MADRS-labeled date units: {date_df['MADRS'].notna().sum()}")
    return date_df

def _safe_pearsonr(x: np.ndarray, y: np.ndarray):
    if len(x) < 2 or np.std(x) <= 0 or np.std(y) <= 0:
        return (np.nan, np.nan)
    if pearsonr is not None:
        r_val, p_val = pearsonr(x, y)
        return (float(r_val), float(p_val))
    r_val = float(np.corrcoef(x, y)[0, 1])
    return (r_val, np.nan)

def _linear_fit_ci95(x: np.ndarray, y: np.ndarray, x_line: np.ndarray):
    if len(x) < 3 or np.std(x) <= 0:
        return (None, None, None)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x_line + intercept
    y_pred_at_x = slope * x + intercept
    resid = y - y_pred_at_x
    n = len(x)
    dof = n - 2
    if dof <= 0:
        return (y_hat, None, None)
    sse = float(np.sum(resid ** 2))
    s_err = float(np.sqrt(sse / dof))
    x_mean = float(np.mean(x))
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 0:
        return (y_hat, None, None)
    if student_t is not None:
        tcrit = float(student_t.ppf(0.975, dof))
    else:
        tcrit = 1.96
    se_mean = s_err * np.sqrt(1.0 / n + (x_line - x_mean) ** 2 / sxx)
    margin = tcrit * se_mean
    ci_low = y_hat - margin
    ci_high = y_hat + margin
    return (y_hat, ci_low, ci_high)

def _cluster_colors_by_pc2(frame_cluster_df: pd.DataFrame, k_clusters: int) -> dict:
    order = frame_cluster_df[frame_cluster_df['cluster'] >= 0].groupby('cluster')['pc2'].mean().sort_values(ascending=False).index.tolist()
    position_colors = ['#7DB0AD', '#8ED995', '#5F406A']
    return {cluster: position_colors[rank] if rank < len(position_colors) else CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)] for rank, cluster in enumerate(order[:k_clusters])}

def _draw_madrs_cluster_proportion_ax(ax, long_df: pd.DataFrame, k_clusters: int, annotate_dates: bool, color_by_cluster=None):
    stats_rows = []
    for c in range(k_clusters):
        sub = long_df[long_df['cluster_idx'] == c].copy()
        if sub.empty:
            continue
        x = sub['cluster_proportion'].to_numpy(dtype=float)
        y = sub['MADRS'].to_numpy(dtype=float)
        color = (color_by_cluster or {}).get(c, CLUSTER_COLORS[c % len(CLUSTER_COLORS)])
        r_val, p_val = _safe_pearsonr(x, y)
        p_str = f'{p_val:.3f}' if not np.isnan(p_val) else 'nan'
        r_str = f'{r_val:.3f}' if not np.isnan(r_val) else 'nan'
        legend_label = f'Cluster {c + 1} (r={r_str}, p={p_str})'
        ax.scatter(x, y, s=22, alpha=MADRS_SCATTER_ALPHA, color=color, edgecolors='none', linewidths=0.0, label=legend_label)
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
                ax.annotate(str(row['date']), (row['cluster_proportion'], row['MADRS']), fontsize=7, alpha=0.65)
        stats_rows.append({'cluster': int(c + 1), 'n_points': int(len(sub)), 'pearson_r': r_val, 'pearson_p': p_val})
    ax.set_xlabel('Cluster Proportion (Time Spent in Cluster)', fontsize=9)
    ax.set_ylabel('MADRS', fontsize=9)
    ax.set_title('MADRS vs Cluster Proportion', fontsize=9)
    y_max = float(np.nanmax(long_df['MADRS'].to_numpy(dtype=float)))
    upper = max(1.0, y_max * 1.05)
    ax.set_ylim(bottom=-0.5, top=upper)
    ax.grid(False)
    ax.tick_params(axis='both', labelsize=8)
    ax.legend(loc='best', fontsize=6, title_fontsize=6)
    ax.margins(x=0.02, y=0.02)
    return stats_rows

def plot_madrs_vs_cluster_proportion(long_df: pd.DataFrame, output_dir: str, k_clusters: int, annotate_dates: bool, color_by_cluster=None):
    if long_df.empty:
        raise ValueError('No rows available for plotting after filtering.')
    fig, ax = plt.subplots(figsize=(2.6, 2.4))
    stats_rows = _draw_madrs_cluster_proportion_ax(ax=ax, long_df=long_df, k_clusters=k_clusters, annotate_dates=annotate_dates, color_by_cluster=color_by_cluster)
    fig.tight_layout()
    plot_path = os.path.join(output_dir, 'madrs_vs_cluster_proportion_scatter.pdf')
    png_path = os.path.join(output_dir, 'madrs_vs_cluster_proportion_scatter.png')
    fig.savefig(plot_path, bbox_inches='tight')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    stats_df = pd.DataFrame(stats_rows)
    stats_path = os.path.join(output_dir, 'madrs_cluster_correlation_stats.csv')
    stats_df.to_csv(stats_path, index=False)
    print(f'Saved plot: {plot_path}')
    print(f'Saved plot: {png_path}')
    print(f'Saved correlation stats: {stats_path}')
    return (plot_path, stats_path)

def _draw_pc_scatter_by_cluster_ax(ax, frame_cluster_df: pd.DataFrame, k_clusters: int, explained_variance=None, color_by_cluster=None):
    color_by_cluster = color_by_cluster or _cluster_colors_by_pc2(frame_cluster_df, k_clusters)
    for c in range(k_clusters):
        sub = frame_cluster_df[frame_cluster_df['cluster'] == c]
        if sub.empty:
            continue
        color = color_by_cluster.get(c, CLUSTER_COLORS[c % len(CLUSTER_COLORS)])
        ax.scatter(sub['pc1'].to_numpy(dtype=float), sub['pc2'].to_numpy(dtype=float), s=1.5, alpha=0.6, color=color, edgecolors='none', label=f'Cluster {c + 1}')
    noise = frame_cluster_df[frame_cluster_df['cluster'] < 0]
    if not noise.empty:
        ax.scatter(noise['pc1'].to_numpy(dtype=float), noise['pc2'].to_numpy(dtype=float), s=1.5, alpha=0.4, color='#999999', edgecolors='none', label='Noise')
    if explained_variance is None:
        xlabel, ylabel = ('PC1', 'PC2')
    else:
        xlabel = f'PC1 ({explained_variance[0] * 100:.1f}% var)'
        ylabel = f'PC2 ({explained_variance[1] * 100:.1f}% var)'
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f'K-means clustering (k={k_clusters}) on PCA of FAU features')
    ax.grid(False)
    ax.legend(loc='best', title='Cluster')
    ax.margins(x=0.02, y=0.02)

def plot_pc_scatter_by_cluster(frame_cluster_df: pd.DataFrame, output_dir: str, k_clusters: int, explained_variance=None, color_by_cluster=None):
    if frame_cluster_df.empty:
        raise ValueError('No frame-level rows available for PC scatter plotting.')
    fig, ax = plt.subplots(figsize=(6, 6))
    _draw_pc_scatter_by_cluster_ax(ax=ax, frame_cluster_df=frame_cluster_df, k_clusters=k_clusters, explained_variance=explained_variance, color_by_cluster=color_by_cluster)
    fig.tight_layout()
    pc_plot_path = os.path.join(output_dir, 'pc1_pc2_scatter_by_cluster.png')
    fig.savefig(pc_plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved PC scatter: {pc_plot_path}')
    return pc_plot_path


def build_long_plot_df(date_df: pd.DataFrame, k_clusters: int) -> pd.DataFrame:
    prop_cols = [f'p_cluster_{c}' for c in range(k_clusters)]
    long_df = date_df.melt(id_vars=['unit_id', 'date', 'MADRS', 'n_frames_total'], value_vars=prop_cols, var_name='cluster_col', value_name='cluster_proportion')
    long_df['cluster_idx'] = long_df['cluster_col'].str.replace('p_cluster_', '', regex=False).astype(int)
    long_df['cluster_label'] = (long_df['cluster_idx'] + 1).astype(int)
    long_df['cluster_proportion'] = pd.to_numeric(long_df['cluster_proportion'], errors='coerce')
    long_df['MADRS'] = pd.to_numeric(long_df['MADRS'], errors='coerce')
    long_df = long_df.dropna(subset=['cluster_proportion', 'MADRS']).reset_index(drop=True)
    return long_df
