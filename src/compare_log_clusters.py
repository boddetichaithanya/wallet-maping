import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans

project_folder = Path(__file__).resolve().parent.parent

scaled_features = pd.read_csv(
    project_folder / "scaled_log_wallet_features.csv",
    index_col=0
)

for k in [2, 3, 4, 5]:

    print(f"\nResults for K = {k}")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    clusters = kmeans.fit_predict(scaled_features)

    cluster_counts = pd.Series(clusters).value_counts().sort_index()

    print("\nWallets in each cluster:")
    print(cluster_counts)

    percentages = (cluster_counts / len(scaled_features)) * 100

    print("\nCluster percentages:")
    print(percentages.round(2))