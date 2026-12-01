
import pandas as pd
from pathlib import Path
from sklearn.cluster import AgglomerativeClustering

# Get main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load scaled log features
features = pd.read_csv(
    project_folder / "scaled_log_wallet_features.csv",
    index_col=0
)

# Create Agglomerative model
agg = AgglomerativeClustering(
    n_clusters=3
)

# Assign clusters
clusters = agg.fit_predict(features)

# Add cluster labels
features["Cluster"] = clusters

# Count wallets in each cluster
print("Agglomerative Cluster Distribution:")
print(features["Cluster"].value_counts().sort_index())

# Calculate percentages
percentages = (
    features["Cluster"].value_counts(normalize=True).sort_index()
    * 100
)

print("\nCluster Percentages:")
print(percentages.round(2))

# Save results
features.to_csv(
    project_folder / "wallet_clusters_agglomerative.csv"
)

print("\nAgglomerative results saved successfully!")
