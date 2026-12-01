import pandas as pd

# Load dataset
df = pd.read_csv(
    "data/LPsubG1_0.5_TransEdgelist.txt",
    header=None
)

# Give column names
df.columns = ["source", "target", "amount", "timestamp"]

# Check missing values
print("Missing values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate records:")
print(df.duplicated().sum())

# Check negative amounts
print("\nNegative amounts:")
print((df["amount"] < 0).sum())

# Check zero amounts
print("\nZero amounts:")
print((df["amount"] == 0).sum())

# Remove duplicate records
df_clean = df.drop_duplicates()

# Display original and cleaned dataset sizes
print("\nOriginal dataset shape:")
print(df.shape)

print("\nCleaned dataset shape:")
print(df_clean.shape)