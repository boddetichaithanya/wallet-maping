
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Get the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load log transformed features
log_features = pd.read_csv(
    project_folder / "log_wallet_features.csv",
    index_col=0
)

# Create StandardScaler object
scaler = StandardScaler()

# Apply feature scaling
scaled_log_features = scaler.fit_transform(log_features)

# Convert into DataFrame
scaled_log_features = pd.DataFrame(
    scaled_log_features,
    columns=log_features.columns,
    index=log_features.index
)

# Display results
print("Scaled Log Features:")
print(scaled_log_features.head())

print("\nScaled Log Features Shape:")
print(scaled_log_features.shape)

# Save scaled features
scaled_log_features.to_csv(
    project_folder / "scaled_log_wallet_features.csv"
)

print("\nScaled log features saved successfully!")
