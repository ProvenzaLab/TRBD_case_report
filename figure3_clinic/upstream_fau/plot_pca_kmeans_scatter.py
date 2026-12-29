import pandas as pd
import numpy as np
import os
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PATH_ = "clean/behavior_analysis/FAUs"
N_CLUSTERS = 3
RANDOM_STATE = 42
USE_SCALING = True
N_PCA_COMPONENTS = 2

audio_features = ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU11", "AU12", "AU13", "AU14", "AU15", "AU16", "AU17", "AU18", "AU19", "AU20", "AU22", "AU23", "AU24", "AU25", "AU26", "AU27", "AU32", "AU38", "AU39", "FAU_L1", "FAU_R1", "FAU_L2", "FAU_R2", "FAU_L4", "FAU_R4", "FAU_L6", "FAU_R6", "FAU_L10", "FAU_R10", "FAU_L12", "FAU_R12", "FAU_L14", "FAU_R14"]

files_ = [f for f in os.listdir(PATH_) if f.endswith(".csv") and "clinical_scores" not in f]

# load per-video frame-level features from all dates, pooled (no leave-one-out)
all_dfs = []
for file in files_:
    df_ = pd.read_csv(os.path.join(PATH_, file))
    df_ = df_.query("mp_face_detected == True")
    if df_.empty:
        continue
    all_dfs.append(df_[audio_features].reset_index(drop=True))

df_all = pd.concat(all_dfs, axis=0).reset_index(drop=True)

if USE_SCALING:
    X = StandardScaler().fit_transform(df_all)
else:
    X = df_all.to_numpy()

pca = PCA(n_components=N_PCA_COMPONENTS, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X)

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE)
labels = kmeans.fit_predict(X_pca)

CLUSTER_COLORS = ["#7F518A", "#6FB1B0", "#8ED995"]

fig, ax = plt.subplots(figsize=(6, 6))
colors = [CLUSTER_COLORS[label] for label in labels]
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, s=0.25, alpha=0.6)
handles = [
    plt.Line2D([0], [0], marker="o", linestyle="", color=CLUSTER_COLORS[c], label=f"Cluster {c}")
    for c in range(N_CLUSTERS)
]
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)")
ax.set_title("K-means clustering (k=3) on PCA of FAU features, all folds pooled")
ax.legend(handles=handles, title="Cluster")

plt.tight_layout()
plt.savefig("clean/behavior_analysis/figures/pca_kmeans_scatter_all_data.png", dpi=300)
