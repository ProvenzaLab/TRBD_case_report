import pandas as pd
import os
from matplotlib import pyplot as plt
import seaborn as sns

fname = "TRBD001_interview_features_all.csv"
df = pd.read_csv(fname)

# plot kde of valence, arousal, dominance with hue being the programming_session
# use a colorblind-friendly colormap, such as "viridis"

programming_session_order = [
    "Pre-surgical Baseline",
    "Post-surgical Baseline",
    "DBS Activation",
    "1 wk post",
    "3 wk post",
    "2 month post",
    "3 month post",
    "4 month post",
    "5 month post",
    "6 month post",
    "7 month post",
    "8 month post",
    "9 month post",
    "10 month post",
    "12 month post",
    "13 month post (D/C Visit 1)",
    "13 month post (D/C Visit 2)",
]

plt.figure(figsize=(10, 15))
plt.subplot(3, 1, 1)
sns.kdeplot(data=df, x="valence", hue="programming_session", fill=True, palette="viridis", common_norm=False, hue_order=programming_session_order)
plt.subplot(3, 1, 2)
sns.kdeplot(data=df, x="arousal", hue="programming_session", fill=True, palette="viridis", common_norm=False, hue_order=programming_session_order)
plt.subplot(3, 1, 3)
sns.kdeplot(data=df, x="dominance", hue="programming_session", fill=True, palette="viridis", common_norm=False, hue_order=programming_session_order)
plt.savefig("figures/interview_features.pdf", bbox_inches="tight")

# make the same in a boxplot, overlayed by swarmplot, hue being the programming_session, and save as a pdf
# melt the dataframe s.t. "valence", "arousal", "dominance" are in a single column called "feature", and the values are in a column called "value"
df_melted = df.melt(id_vars=["programming_session"], value_vars=["valence", "arousal", "dominance"], var_name="feature", value_name="value")
plt.figure(figsize=(4, 3))

sns.boxplot(
    data=df_melted,
    hue="programming_session",
    y="value",
    x="feature",
    palette="viridis",
    hue_order=programming_session_order,
    showfliers=False,
    showmeans=True,
    meanprops={"markersize": 0.2},
)
# sns.swarmplot(data=df_melted, hue="programming_session",
#               y="value", x="feature", color=".25", hue_order=programming_session_order,
#               legend=False, dodge=True, alpha=0.3)
plt.savefig("figures/interview_features_boxplot.pdf")
