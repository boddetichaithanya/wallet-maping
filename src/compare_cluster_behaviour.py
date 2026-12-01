
import pandas as pd
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent

# Load original wallet features
features = pd.read_csv(
    project_folder / "wallet_features.csv",
    index_col=0
)

# Load clustering results
kmeans_data = pd.read_csv(
    project_folder / "wallet_clusters_log.csv",
    index_col=0
)

agg_data = pd.read_csv(
    project_folder / "wallet_clusters_agglomerative.csv",
    index_col=0
)

# Analyse K-Means
kmeans_features = features.copy()
kmeans_features["Cluster"] = kmeans_data["Cluster"]

print("\nK-Means Cluster Behaviour:")
print(
    kmeans_features.groupby("Cluster")
    .mean()
    .round(2)
)

# Analyse Agglomerative
agg_features = features.copy()
agg_features["Cluster"] = agg_data["Cluster"]

print("\nAgglomerative Cluster Behaviour:")
print(
    agg_features.groupby("Cluster")
    .mean()
    .round(2)
)

# Check receiving-only wallets
receiving_only = features[
    features["outgoing_transactions"] == 0
]

print("\nWallets with zero outgoing transactions:")
print(len(receiving_only))

print("\nReceiving-only wallet sample:")
print(receiving_only.head())

print("\nAnalysis completed successfully!")

# Get wallet IDs in Agglomerative Cluster 2
cluster_2_wallets = set(
    agg_data[agg_data["Cluster"] == 2].index
)

# Get wallet IDs with zero outgoing transactions
receiving_only_wallets = set(
    features[features["outgoing_transactions"] == 0].index
)

# Compare both groups
print("\nAre all Cluster 2 wallets receiving-only?")
print(cluster_2_wallets == receiving_only_wallets)

print("\nNumber of matching wallets:")
print(len(cluster_2_wallets.intersection(receiving_only_wallets)))

print("\nCluster 2 wallet count:")
print(len(cluster_2_wallets))