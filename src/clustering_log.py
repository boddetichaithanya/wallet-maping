
import pandas as pd
from sklearn.cluster import KMeans
from pathlib import Path

# Get the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load scaled log features
scaled_features = pd.read_csv(
    project_folder / "scaled_log_wallet_features.csv",
    index_col=0
)

# Create K-Means model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train model and assign clusters
clusters = kmeans.fit_predict(scaled_features)

# Add cluster labels
scaled_features["Cluster"] = clusters

# Display results
print("Clustering Results:")
print(scaled_features.head(10))

# Count wallets in each cluster
print("\nWallets in Each Cluster:")
print(scaled_features["Cluster"].value_counts())

# Save results
scaled_features.to_csv(
    project_folder / "wallet_clusters_log.csv"
)

print("\nLog-based clustering results saved successfully!")
