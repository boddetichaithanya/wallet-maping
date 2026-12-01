
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA

# Get main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load scaled log features
scaled_features = pd.read_csv(
    project_folder / "scaled_log_wallet_features.csv",
    index_col=0
)

# Load cluster results
cluster_data = pd.read_csv(
    project_folder / "wallet_clusters_log.csv",
    index_col=0
)

# Extract cluster labels
clusters = cluster_data["Cluster"]

# Create PCA model
pca = PCA(n_components=2)

# Reduce 7 features into 2 components
pca_features = pca.fit_transform(scaled_features)

# Convert PCA results into DataFrame
pca_df = pd.DataFrame(
    pca_features,
    columns=["PC1", "PC2"],
    index=scaled_features.index
)

# Add cluster labels
pca_df["Cluster"] = clusters

# Display PCA results
print("PCA Results:")
print(pca_df.head())

# Print explained variance
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print(
    "\nTotal Explained Variance:",
    pca.explained_variance_ratio_.sum()
)

# Draw scatter plot
plt.figure(figsize=(8, 6))

for cluster in sorted(pca_df["Cluster"].unique()):

    cluster_points = pca_df[
        pca_df["Cluster"] == cluster
    ]

    plt.scatter(
        cluster_points["PC1"],
        cluster_points["PC2"],
        label=f"Cluster {cluster}",
        alpha=0.6
    )

plt.title("Wallet Clusters using PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True)

plt.show()

# Save PCA results
pca_df.to_csv(
    project_folder / "pca_wallet_clusters.csv"
)

print("\nPCA results saved successfully!")
