
import pandas as pd
from sklearn.cluster import KMeans
from pathlib import Path

# Get the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load scaled wallet features
scaled_features = pd.read_csv(
    project_folder / "scaled_wallet_features.csv",
    index_col=0
)

# Display scaled features
print("Scaled Wallet Features:")
print(scaled_features.head())

print("\nScaled Features Shape:")
print(scaled_features.shape)

# Create K-Means model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train the model and create clusters
clusters = kmeans.fit_predict(scaled_features)

# Add cluster labels to wallet features
scaled_features["Cluster"] = clusters

# Display cluster results
print("\nCluster Results:")
print(scaled_features.head(10))

# Count wallets in each cluster
print("\nWallets in Each Cluster:")
print(scaled_features["Cluster"].value_counts())

# Save clustering results
scaled_features.to_csv(
    project_folder / "wallet_clusters.csv"
)

print("\nClustering results saved successfully!")
