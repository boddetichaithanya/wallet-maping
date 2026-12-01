
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from pathlib import Path

# Get the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load scaled wallet features
scaled_features = pd.read_csv(
    project_folder / "scaled_wallet_features.csv",
    index_col=0
)

# Create an empty list to store inertia values
inertia_values = []

# Test different K values
for k in range(1, 11):

    # Create K-Means model
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    # Train the model
    kmeans.fit(scaled_features)

    # Store inertia
    inertia_values.append(kmeans.inertia_)

# Plot the Elbow graph
plt.plot(range(1, 11), inertia_values, marker="o")

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.show()
