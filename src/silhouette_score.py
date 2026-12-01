
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Get the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load scaled wallet features
scaled_features = pd.read_csv(
    project_folder / "scaled_wallet_features.csv",
    index_col=0
)

# Create an empty list to store silhouette scores
silhouette_scores = []

# Test different K values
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

    # Store the score
    silhouette_scores.append(score)

    print(f"K = {k}, Silhouette Score = {score:.4f}")

# Plot the silhouette scores
plt.plot(range(2, 11), silhouette_scores, marker="o")

plt.title("Silhouette Score Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")

plt.show()
