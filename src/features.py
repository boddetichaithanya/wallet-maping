import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(
    "data/LPsubG1_0.5_TransEdgelist.txt",
    header=None
)

# Give column names
df.columns = ["source", "target", "amount", "timestamp"]

# Calculate outgoing transactions
outgoing = df.groupby("source").agg(
    outgoing_transactions=("target", "count"),
    total_outgoing_value=("amount", "sum"),
    unique_outgoing_wallets=("target", "nunique")
)

# Display first 5 wallets
print(outgoing.head())


# Calculate incoming transactions
incoming = df.groupby("target").agg(
    incoming_transactions=("source", "count"),
    total_incoming_value=("amount", "sum"),
    unique_incoming_wallets=("source", "nunique")
)

# Display first 5 wallets
print("\nIncoming Wallet Features:")
print(incoming.head())

# Combine outgoing and incoming features
features = outgoing.join(incoming, how="outer")

# Fill missing values with 0
features = features.fillna(0)

# Calculate total transactions
features["total_transactions"] = (
    features["outgoing_transactions"] +
    features["incoming_transactions"]
)

# Display wallet features
print("\nComplete Wallet Features:")
print(features.head())

# Display shape
print("\nWallet Features Shape:")
print(features.shape)

print(features.describe())


# Select wallets having 0 to 100 outgoing transactions
small_wallets = features[
    features["outgoing_transactions"] <= 100
]

# Plot histogram
plt.hist(small_wallets["outgoing_transactions"], bins=20)

plt.title("Distribution of Outgoing Transactions (0-100)")
plt.xlabel("Number of Transactions")
plt.ylabel("Number of Wallets")

plt.show()

# Plot incoming transactions
plt.hist(features["incoming_transactions"], bins=50)

plt.title("Distribution of Incoming Transactions")
plt.xlabel("Number of Incoming Transactions")
plt.ylabel("Number of Wallets")

plt.show()


# Calculate correlation
correlation = features[["outgoing_transactions", "incoming_transactions"]].corr()

# Display correlation
print("\nCorrelation:")
print(correlation)


# Calculate correlation between all features
correlation_matrix = features.corr()

# Create heatmap
plt.figure(figsize=(10, 6))

plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)

# Add feature names
plt.xticks(range(len(correlation_matrix.columns)),
           correlation_matrix.columns, rotation=90)

plt.yticks(range(len(correlation_matrix.columns)),
           correlation_matrix.columns)

# Add color bar
plt.colorbar()

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.show()

# Create box plot
plt.figure(figsize=(8, 4))

plt.boxplot(features["outgoing_transactions"])

plt.title("Outliers in Outgoing Transactions")
plt.ylabel("Number of Transactions")

plt.show()

# Create box plot for incoming transactions
plt.figure(figsize=(8, 4))

plt.boxplot(features["incoming_transactions"])

plt.title("Outliers in Incoming Transactions")
plt.ylabel("Number of Transactions")

plt.show()

# Save wallet features into a CSV file
features.to_csv("wallet_features.csv")

print("\nWallet features saved successfully!")