
import pandas as pd
from pathlib import Path

# Get main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load original wallet features
features = pd.read_csv(
    project_folder / "wallet_features.csv",
    index_col=0
)

# Load K-Means clustering results (K = 3)
cluster_data = pd.read_csv(
    project_folder / "wallet_clusters_log.csv",
    index_col=0
)

# Get cluster labels
clusters = cluster_data["Cluster"]

# Add cluster labels to original features
features["Cluster"] = clusters

# Calculate average feature values
cluster_average = features.groupby("Cluster").mean()

# Display average behaviour
print("Average Behaviour of Each Cluster:")
print(cluster_average.round(2))

# Calculate median feature values
cluster_median = features.groupby("Cluster").median()

# Display median behaviour
print("\nMedian Behaviour of Each Cluster:")
print(cluster_median.round(2))

# Display number of wallets in each cluster
print("\nWallet Count in Each Cluster:")
print(features["Cluster"].value_counts().sort_index())

# Save analysis
cluster_average.to_csv(
    project_folder / "cluster_average_k3.csv"
)

cluster_median.to_csv(
    project_folder / "cluster_median_k3.csv"
)

print("\nCluster interpretation completed successfully!")
