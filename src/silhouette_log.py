import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Get main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load log-scaled features
scaled_features = pd.read_csv(
    project_folder / "scaled_log_wallet_features.csv",
    index_col=0
)

# Test different numbers of clusters
for k in range(2, 11):

    # Create K-Means model
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    # Assign clusters
    clusters = kmeans.fit_predict(scaled_features)

    # Calculate silhouette score
    score = silhouette_score(
        scaled_features,
        clusters
    )

    print(f"K = {k}, Silhouette Score = {score:.4f}")   