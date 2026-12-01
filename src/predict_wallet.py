
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# Find the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load the saved scaler
scaler = joblib.load(
    project_folder / "models" / "wallet_scaler.pkl"
)

# Load the saved cluster centres
centroids = pd.read_csv(
    project_folder / "models" / "agg_cluster_centroids.csv",
    index_col=0
)

# Get the exact feature order used during training
feature_names = list(scaler.feature_names_in_)

print("Enter the unknown wallet's transaction details:")

# Get six basic transaction features from the user
wallet_data = {}

wallet_data["outgoing_transactions"] = float(
    input("Number of outgoing transactions: ")
)

wallet_data["total_outgoing_value"] = float(
    input("Total outgoing value: ")
)

wallet_data["unique_outgoing_wallets"] = float(
    input("Number of unique outgoing wallets: ")
)

wallet_data["incoming_transactions"] = float(
    input("Number of incoming transactions: ")
)

wallet_data["total_incoming_value"] = float(
    input("Total incoming value: ")
)

wallet_data["unique_incoming_wallets"] = float(
    input("Number of unique incoming wallets: ")
)

# Calculate total transactions automatically
wallet_data["total_transactions"] = (
    wallet_data["outgoing_transactions"]
    + wallet_data["incoming_transactions"]
)

# Convert the input into a DataFrame
new_wallet = pd.DataFrame(
    [wallet_data],
    columns=feature_names
)

# Check that values are not negative
if (new_wallet < 0).any().any():
    raise ValueError("Transaction features cannot be negative!")

# Apply the same log transformation used during training
log_wallet = np.log1p(new_wallet)

# Apply the previously saved scaler
scaled_wallet = scaler.transform(log_wallet)

# Calculate distance from each cluster centre
distances = np.linalg.norm(
    centroids.values - scaled_wallet,
    axis=1
)

# Find the closest cluster
predicted_cluster = centroids.index[np.argmin(distances)]

print("\nDistances from cluster centres:")
for cluster, distance in zip(centroids.index, distances):
    print(f"Cluster {cluster}: {distance:.4f}")

print("\nPredicted Cluster:", predicted_cluster)

print("Wallet prediction completed!")
