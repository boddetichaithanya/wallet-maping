
import pandas as pd
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import DBSCAN

from sklearn.metrics import silhouette_score

# Get main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load scaled log features
features = pd.read_csv(
    project_folder / "scaled_log_wallet_features.csv",
    index_col=0
)

# Store algorithm results
results = []

# -------------------------
# 1. K-Means
# -------------------------

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(features)

score = silhouette_score(features, kmeans_labels)

results.append(["K-Means", score])

# -------------------------
# 2. Agglomerative Clustering
# -------------------------

agg = AgglomerativeClustering(
    n_clusters=3
)

agg_labels = agg.fit_predict(features)

score = silhouette_score(features, agg_labels)

results.append(["Agglomerative", score])

# -------------------------
# 3. DBSCAN
# -------------------------

dbscan = DBSCAN(
    eps=0.5,
    min_samples=5
)

dbscan_labels = dbscan.fit_predict(features)

# Remove noise points for silhouette calculation
valid_points = dbscan_labels != -1

if len(set(dbscan_labels[valid_points])) >= 2:

    score = silhouette_score(
        features[valid_points],
        dbscan_labels[valid_points]
    )

    results.append(["DBSCAN", score])

else:
    results.append(["DBSCAN", None])

# Display comparison
comparison = pd.DataFrame(
    results,
    columns=["Algorithm", "Silhouette Score"]
)

print("\nAlgorithm Comparison:")
print(comparison)

# Save comparison
comparison.to_csv(
    project_folder / "algorithm_comparison.csv",
    index=False
)

print("\nAlgorithm comparison saved successfully!")
