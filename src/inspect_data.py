import pandas as pd

# Load dataset
df = pd.read_csv(
    "data/LPsubG1_0.5_TransEdgelist.txt",
    header=None
)

# Give column names
df.columns = ["source", "target", "amount", "timestamp"]

# Display first 5 rows
print(df.head())

# Display dataset shape
print("\nDataset shape:")
print(df.shape)

# Display column information
print("\nDataset information:")
df.info()
