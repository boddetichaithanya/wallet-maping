import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans

# Get main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load original wallet features
features = pd.read_csv(
    project_folder / "wallet_features.csv",
    index_col=0
)

# Load scaled log features
scaled_features = pd.read_csv(
    project_folder / "scaled_log_wallet_features.csv",
    index_col=0
)

# Create K-Means model
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

# Assign clusters
clusters = kmeans.fit_predict(scaled_features)

# Add cluster labels to original features
features["Cluster"] = clusters

# Calculate average original feature values
analysis = features.groupby("Cluster").mean()

print("Cluster Behaviour in Original Values:")
print(analysis.round(2))

# Save results
analysis.to_csv(
    project_folder / "cluster_original_analysis.csv"
)

print("\nOriginal cluster analysis saved successfully!")