
# WalletMap - Crypto Wallet-to-VASP Clustering

## 1. Project Overview

WalletMap is an unsupervised machine learning project that
groups cryptocurrency wallets based on their transaction
behaviour.

The objective is to identify behavioural similarities
between unknown wallets and existing wallet clusters.

The project uses transaction features and clustering
algorithms to discover groups of similar wallets.

## 2. Project Objectives

- Analyse cryptocurrency transaction data.
- Extract wallet-level transaction features.
- Identify similar wallet behaviour.
- Compare different clustering algorithms.
- Assign an unknown wallet to the nearest existing
  behavioural cluster.
- Visualize wallet clusters through a web application.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib
- VS Code

## 4. Machine Learning Algorithms

- K-Means Clustering
- Agglomerative Clustering
- DBSCAN
- Principal Component Analysis (PCA)

## 5. Project Workflow

1. Dataset loading and inspection
2. Data cleaning
3. Exploratory Data Analysis (EDA)
4. Wallet feature engineering
5. Log transformation
6. Feature scaling
7. Clustering
8. Model comparison
9. PCA visualization
10. Cluster interpretation
11. Unknown wallet cluster assignment
12. Streamlit dashboard development

## 6. Wallet Features

The project extracts seven features:

- Outgoing transactions
- Total outgoing value
- Unique outgoing wallets
- Incoming transactions
- Total incoming value
- Unique incoming wallets
- Total transactions

## 7. Clustering Results

Agglomerative Clustering with three clusters:

| Cluster | Wallet Count |
|---------|--------------|
| 0       | 1229         |
| 1       | 2051         |
| 2       | 552          |

Cluster 2 contains receiving-only wallets in the
analysed dataset.

## 8. Streamlit Application

The application allows users to:

- Enter wallet transaction details.
- Predict the nearest behavioural cluster.
- View distances from cluster centres.
- View cluster behavioural interpretations.
- Explore cluster distribution charts.

## 9. How to Run the Project

### Step 1: Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

### Step 2: Navigate to the project folder

cd WalletMap

### Step 3: Create a virtual environment

python -m venv venv

### Step 4: Activate the environment (Windows)

venv\Scripts\activate

### Step 5: Install dependencies

pip install -r requirements.txt

### Step 6: Run the application

streamlit run streamlit_app.py

## 10. Important Note

WalletMap identifies behavioural similarities between
wallets. Clustering results do not independently prove
wallet ownership or identify a specific exchange or VASP.

Reliable VASP identification requires trusted,
labelled reference wallet data.
