
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Find the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Create a folder to save prediction files
models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

# Load the log-transformed wallet features
features = pd.read_csv(
    project_folder / "log_wallet_features.csv",
    index_col=0
)

# Load Agglomerative Clustering labels
cluster_data = pd.read_csv(
    project_folder / "wallet_clusters_agglomerative.csv",
    index_col=0
)

# Get cluster labels in the same wallet order
labels = cluster_data["Cluster"].reindex(features.index)

# Check that every wallet has a cluster label
if labels.isna().any():
    raise ValueError("Some wallets are missing cluster labels!")

# Create and fit the scaler
scaler = StandardScaler()
scaled_values = scaler.fit_transform(features)

# Convert scaled values into a DataFrame
scaled_features = pd.DataFrame(
    scaled_values,
    index=features.index,
    columns=features.columns
)

# Add cluster labels to the scaled features
scaled_features["Cluster"] = labels

# Calculate the centre of each cluster
centroids = scaled_features.groupby("Cluster").mean()

# Save the fitted scaler
joblib.dump(scaler, models_folder / "wallet_scaler.pkl")

# Save the cluster centres
centroids.to_csv(models_folder / "agg_cluster_centroids.csv")

print("Scaler saved successfully!")
print("\nCluster centres:")
print(centroids)

print("\nPrediction preparation completed!")
