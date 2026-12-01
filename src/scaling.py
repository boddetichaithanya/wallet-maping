
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Get the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load wallet features
features = pd.read_csv(
    project_folder / "wallet_features.csv",
    index_col=0
)

# Create StandardScaler object
scaler = StandardScaler()

# Apply feature scaling
scaled_features = scaler.fit_transform(features)

# Convert into DataFrame
scaled_features = pd.DataFrame(
    scaled_features,
    columns=features.columns,
    index=features.index
)

# Display results
print("Scaled Wallet Features:")
print(scaled_features.head())

print("\nScaled Features Shape:")
print(scaled_features.shape)

# Save scaled features
scaled_features.to_csv(
    project_folder / "scaled_wallet_features.csv"
)

print("\nScaled features saved successfully!")
