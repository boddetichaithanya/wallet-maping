# WalletMap – Crypto Wallet-to-VASP Clustering

WalletMap is a machine learning project that analyzes cryptocurrency wallet transaction patterns and groups wallets based on their transaction behaviour using unsupervised learning algorithms.

The project focuses on identifying behavioural patterns in cryptocurrency wallets through transaction-based feature engineering and clustering techniques.

## Project Overview

Cryptocurrency transactions generate large amounts of data. Analyzing wallet activity can help identify similarities in transaction behaviour and discover groups of wallets with similar characteristics.

WalletMap uses transaction data to extract wallet-level features and applies clustering algorithms to group wallets based on their activity patterns.

## Objectives

- Analyze cryptocurrency wallet transaction data.
- Extract meaningful wallet-level behavioural features.
- Apply data preprocessing and feature scaling.
- Identify wallet groups using clustering algorithms.
- Compare different clustering techniques.
- Visualize and interpret wallet clusters.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit

## Dataset

The project uses cryptocurrency transaction data containing wallet addresses and transaction information.

**Dataset details:**
- Original records: 225,714
- Columns: Source, Target, Amount, Timestamp
- Duplicate records removed: 16,594
- Cleaned transaction records: 209,120

The cleaned transaction data is used to generate wallet-level behavioural features.

## Feature Engineering

Transaction-level data is transformed into wallet-level features.

The following seven features are extracted:

1. Outgoing Transactions
2. Total Outgoing Value
3. Unique Outgoing Wallets
4. Incoming Transactions
5. Total Incoming Value
6. Unique Incoming Wallets
7. Total Transactions

The resulting feature dataset contains 3,832 wallets and 7 features.

## Data Preprocessing

The following preprocessing techniques are applied:

- Removal of duplicate transactions.
- Wallet-level feature aggregation.
- Log transformation to handle skewed transaction values.
- Feature scaling to normalize numerical features.
- Principal Component Analysis (PCA) for dimensionality reduction and visualization.

## Machine Learning Algorithms

WalletMap explores three unsupervised clustering algorithms:

### 1. K-Means Clustering
Groups wallets into clusters based on similarities in their transaction features.

### 2. Agglomerative Clustering
Uses a hierarchical clustering approach to identify groups of wallets with similar behavioural patterns.

### 3. DBSCAN
Identifies dense groups of wallets and detects potential outliers or noise.

## Model Evaluation

Silhouette Score is used to evaluate clustering quality.

| Algorithm | Silhouette Score |
|---|---:|
| K-Means | 0.3281 |
| Agglomerative Clustering | 0.4000 |
| DBSCAN | 0.1934 |

**Best Silhouette Score:** Agglomerative Clustering (0.4000).

The evaluation indicates that Agglomerative Clustering achieved the highest silhouette score among the three compared algorithms on the evaluated feature representation.

### PCA Results

The first two principal components explain approximately 81.33% of the total variance.

- Principal Component 1: 52.89%
- Principal Component 2: 28.45%

## Project Structure

```text
WalletMap/
│
├── src/
│   ├── Data preprocessing scripts
│   ├── Feature engineering scripts
│   ├── Clustering scripts
│   └── Model evaluation scripts
│
├── data/
│   └── Processed transaction data
│
├── results/
│   └── Clustering results and comparisons
│
├── streamlit_app.py
├── requirements.txt
├── README.md
└── .gitignore
```

*The folder structure above describes the intended organization. Adjust filenames to match the actual repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/WalletMap.git
```

### 2. Navigate to the Project

```bash
cd WalletMap
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run streamlit_app.py
```

## Key Learnings

- Data cleaning and preprocessing of transaction datasets.
- Feature engineering from cryptocurrency transaction records.
- Handling skewed numerical data using log transformation.
- Applying feature scaling and PCA.
- Implementing and comparing unsupervised machine learning algorithms.
- Evaluating clustering performance using Silhouette Score.
- Developing an interactive application using Streamlit.

## Future Improvements

- Explore additional clustering algorithms.
- Improve wallet behavioural classification.
- Add interactive cluster visualizations.
- Analyze larger cryptocurrency transaction datasets.
- Explore wallet-to-VASP attribution using reliable labelled data.

## Disclaimer

WalletMap is an educational and analytical machine learning project. Clustering results indicate similarities in transaction behaviour and do not independently establish wallet ownership, identity, or VASP affiliation.

---

**Developed as a Machine Learning Project – WalletMap**
