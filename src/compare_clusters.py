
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

# Compare different K values
for k in [2, 3, 4]:

    print(f"\nResults for K = {k}")

    # Create K-Means model
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    # Assign wallets to clusters
    clusters = kmeans.fit_predict(scaled_features)

    # Count wallets in each cluster
    cluster_counts = pd.Series(clusters).value_counts().sort_index()

    print(cluster_counts)

    # Calculate percentage of wallets in each cluster
    cluster_percentages = (
        cluster_counts / len(scaled_features)
    ) * 100

    print("\nCluster Percentages:")
    print(cluster_percentages.round(2))
