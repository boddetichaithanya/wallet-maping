
import pandas as pd
import numpy as np
from pathlib import Path

# Get the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load wallet features
features = pd.read_csv(
    project_folder / "wallet_features.csv",
    index_col=0
)

# Apply log transformation
log_features = np.log1p(features)

# Display original features
print("Original Wallet Features:")
print(features.head())

# Display transformed features
print("\nLog Transformed Features:")
print(log_features.head())

# Display shapes
print("\nOriginal Shape:")
print(features.shape)

print("\nLog Transformed Shape:")
print(log_features.shape)

# Save transformed features
log_features.to_csv(
    project_folder / "log_wallet_features.csv"
)

print("\nLog transformed features saved successfully!")
