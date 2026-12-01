
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# Find the main project folder
project_folder = Path(__file__).resolve().parent

# Load the saved scaler
scaler = joblib.load(
    project_folder / "models" / "wallet_scaler.pkl"
)

# Load the cluster centres
centroids = pd.read_csv(
    project_folder / "models" / "agg_cluster_centroids.csv",
    index_col=0
)

# Get feature names
feature_names = list(scaler.feature_names_in_)

# Configure the web page
st.set_page_config(
    page_title="WalletMap",
    page_icon="💰",
    layout="centered"
)

# Application heading
st.title("💰 WalletMap")
st.subheader("Crypto Wallet-to-VASP Clustering")

st.write(
    "Enter wallet transaction details to find "
    "the most similar behavioural cluster."
)

st.divider()

# Input section
st.header("Wallet Transaction Details")

col1, col2 = st.columns(2)

with col1:
    outgoing_transactions = st.number_input(
        "Outgoing Transactions",
        min_value=0,
        value=10
    )

    total_outgoing_value = st.number_input(
        "Total Outgoing Value",
        min_value=0.0,
        value=500.0
    )

    unique_outgoing_wallets = st.number_input(
        "Unique Outgoing Wallets",
        min_value=0,
        value=5
    )

with col2:
    incoming_transactions = st.number_input(
        "Incoming Transactions",
        min_value=0,
        value=8
    )

    total_incoming_value = st.number_input(
        "Total Incoming Value",
        min_value=0.0,
        value=300.0
    )

    unique_incoming_wallets = st.number_input(
        "Unique Incoming Wallets",
        min_value=0,
        value=4
    )

# Calculate total transactions
total_transactions = (
    outgoing_transactions + incoming_transactions
)

st.write("Total Transactions:", total_transactions)

# Prediction button
if st.button("Predict Wallet Cluster"):

    # Store wallet information
    wallet_data = {
        "outgoing_transactions": outgoing_transactions,
        "total_outgoing_value": total_outgoing_value,
        "unique_outgoing_wallets": unique_outgoing_wallets,
        "incoming_transactions": incoming_transactions,
        "total_incoming_value": total_incoming_value,
        "unique_incoming_wallets": unique_incoming_wallets,
        "total_transactions": total_transactions
    }

    # Convert input into DataFrame
    new_wallet = pd.DataFrame(
        [wallet_data],
        columns=feature_names
    )

    # Apply log transformation
    log_wallet = np.log1p(new_wallet)

    # Apply saved scaler
    scaled_wallet = scaler.transform(log_wallet)

    # Calculate distances from cluster centres
    distances = np.linalg.norm(
        centroids.values - scaled_wallet,
        axis=1
    )

    # Find nearest cluster
    predicted_cluster = centroids.index[
        np.argmin(distances)
    ]

    
    # Behavioural interpretation
    cluster_meanings = {
        0: "Highly active wallets",
        1: "Less active wallets",
        2: "Receiving-only wallets"
    }

    # Find the nearest distance
    nearest_distance = np.min(distances)

    # Display prediction result
    st.divider()
    st.header("Wallet Prediction Result")

    st.success(
        f"Predicted Cluster: {predicted_cluster}"
    )

    # Display result in three columns
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Predicted Cluster",
            f"Cluster {predicted_cluster}"
        )

    with col2:
        st.metric(
            "Nearest Distance",
            f"{nearest_distance:.4f}"
        )

    with col3:
        st.metric(
            "Total Transactions",
            total_transactions
        )

    # Display behavioural category
    st.subheader("Behavioural Analysis")

    st.info(
        cluster_meanings.get(
            int(predicted_cluster),
            "Unknown behavioural cluster"
        )
    )

    st.write(
        f"The wallet is most similar to Cluster "
        f"{predicted_cluster} because it has the "
        f"smallest distance from that cluster centre."
    )

    # Display distance comparison
    st.subheader("Distance Comparison")

    distance_data = pd.DataFrame({
        "Cluster": [
            f"Cluster {cluster}" for cluster in centroids.index
        ],
        "Distance": distances
    })

    st.bar_chart(
        distance_data.set_index("Cluster")
    )

    st.dataframe(
        distance_data,
        use_container_width=True
    )

    st.caption(
        "This result represents behavioural similarity only. "
        "It does not establish wallet ownership or VASP identity."
    )



# Cluster distribution section
st.divider()

st.header("Wallet Cluster Distribution")

# Load Agglomerative Clustering results
cluster_results = pd.read_csv(
    project_folder / "wallet_clusters_agglomerative.csv",
    index_col=0
)

# Count wallets in each cluster
cluster_counts = (
    cluster_results["Cluster"]
    .value_counts()
    .sort_index()
)

# Create a DataFrame for visualization
distribution_data = pd.DataFrame({
    "Cluster": cluster_counts.index.astype(str),
    "Wallet Count": cluster_counts.values
})

# Display cluster counts
st.subheader("Number of Wallets in Each Cluster")
st.bar_chart(
    distribution_data.set_index("Cluster")
)

# Display pie chart
st.subheader("Cluster Percentage Distribution")
st.write("Percentage of wallets belonging to each cluster.")

st.vega_lite_chart(
    distribution_data,
    {
        "mark": {"type": "arc", "innerRadius": 0},
        "encoding": {
            "theta": {
                "field": "Wallet Count",
                "type": "quantitative"
            },
            "color": {
                "field": "Cluster",
                "type": "nominal"
            },
            "tooltip": [
                {"field": "Cluster", "type": "nominal"},
                {"field": "Wallet Count", "type": "quantitative"}
            ]
        }
    },
    use_container_width=True
)

# Display exact counts and percentages
st.subheader("Cluster Statistics")

distribution_data["Percentage"] = (
    distribution_data["Wallet Count"]
    / distribution_data["Wallet Count"].sum()
    * 100
).round(2)

st.dataframe(
    distribution_data,
    use_container_width=True
)
