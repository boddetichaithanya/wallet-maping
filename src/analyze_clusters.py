import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans

# Get main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load log-transformed features
features = pd.read_csv(
    project_folder / "log_wallet_features.csv",
    index_col=0
)

# Load scaled log features
scaled_features = pd.read_csv(
    project_folder / "scaled_log_wallet_features.csv",
    index_col=0
)

# Create K-Means model with K = 2
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

# Assign clusters
clusters = kmeans.fit_predict(scaled_features)

# Add cluster labels to original log features
features["Cluster"] = clusters

# Calculate average feature values for each cluster
cluster_analysis = features.groupby("Cluster").mean()

# Display results
print("Average Wallet Behaviour in Each Cluster:")
print(cluster_analysis.round(2))

# Save analysis
cluster_analysis.to_csv(
    project_folder / "cluster_analysis.csv"
)

print("\nCluster analysis saved successfully!")