# =========================================================
# IMPORT LIBRARIES
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="GMM Clustering Dashboard",
    page_icon="🎯",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp{
    background-color:#f7f5ff;
}

[data-testid="stSidebar"]{
    background:linear-gradient(
        180deg,
        #d8c8ff 0%,
        #efe9ff 100%
    );
}

.title{
    text-align:center;
    color:#7c3aed;
    font-size:42px;
    font-weight:bold;
}

.subtitle{
    text-align:center;
    color:gray;
    font-size:16px;
}

.metric-card{
    background:white;
    border-radius:15px;
    padding:20px;
    text-align:center;
    box-shadow:0px 4px 12px rgba(0,0,0,0.08);
}

.metric-title{
    color:gray;
    font-size:14px;
}

.metric-value{
    color:#6d28d9;
    font-size:30px;
    font-weight:bold;
}

.stButton > button{
    background:#7c3aed;
    color:white;
    border:none;
    border-radius:10px;
}

h1,h2,h3{
    color:#5b21b6;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class='title'>
🎯 Gaussian Mixture Model Dashboard
</div>

<div class='subtitle'>
Probabilistic Clustering on Mall Customers Dataset
</div>
<br>
""", unsafe_allow_html=True)

# =========================================================
# AUTOMATIC DATA LOADING (Mall Customers)
# =========================================================

@st.cache_data
def load_mall_data():
    # URL to the standard Mall Customers dataset
    url = "Mall_Customers.csv"
    df_loaded = pd.read_csv(url)
    # Rename columns slightly for cleaner visualizations
    df_loaded.rename(columns={
        'Annual Income (k$)': 'Annual Income',
        'Spending Score (1-100)': 'Spending Score'
    }, inplace=True)
    return df_loaded

try:
    df = load_mall_data()
    st.success("Mall Customers Dataset Loaded Successfully!")
except Exception as e:
    st.error(f"Error loading data from source: {e}")
    st.stop()

# =====================================================
# KPI CARDS
# =====================================================

col1, col2, col3, col4 = st.columns(4)

metrics = [
    ("Rows", df.shape[0]),
    ("Columns", df.shape[1]),
    ("Missing Values", df.isnull().sum().sum()),
    ("Features", len(df.columns))
]

for col, (title, value) in zip([col1, col2, col3, col4], metrics):
    with col:
        st.markdown(f"""
        <div class='metric-card'>
        <div class='metric-title'>{title}</div>
        <div class='metric-value'>{value}</div>
        </div>
        """, unsafe_allow_html=True)

# =====================================================
# DATASET PREVIEW
# =====================================================

st.header("📋 Dataset Preview")
st.dataframe(df.head())

# =====================================================
# DATASET INFO
# =====================================================

st.header("📊 Dataset Information")
# Converting types to dataframe for clean rendering in Streamlit
dtype_df = pd.DataFrame(df.dtypes, columns=["Data Type"]).astype(str)
st.dataframe(dtype_df)

# =====================================================
# MISSING VALUES
# =====================================================

st.header("❓ Missing Values")
missing_df = pd.DataFrame(df.isnull().sum(), columns=["Missing Count"])
st.dataframe(missing_df)

# =====================================================
# STATISTICAL SUMMARY
# =====================================================

st.header("📈 Statistical Summary")
st.write(df.describe())

# =====================================================
# NUMERIC COLUMNS
# =====================================================

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

# =====================================================
# HEATMAP
# =====================================================

st.header("🔥 Correlation Heatmap")

fig1, ax1 = plt.subplots(figsize=(10, 6))
sns.heatmap(
    df[numeric_cols].corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax1,
    fmt=".2f"
)
st.pyplot(fig1)

# =====================================================
# HISTOGRAM
# =====================================================

st.header("📉 Histogram Analysis")

hist_col = st.selectbox(
    "Select Column to View Distribution",
    numeric_cols,
    index=min(2, len(numeric_cols)-1)  # Defaults to Annual Income if available
)

fig2, ax2 = plt.subplots(figsize=(8, 4))
sns.histplot(
    df[hist_col],
    kde=True,
    ax=ax2,
    color="#7c3aed"
)
st.pyplot(fig2)

# =====================================================
# FEATURE SELECTION
# =====================================================

st.header("🎯 Feature Selection for GMM")

# Provide smart defaults optimized for Mall Customer clustering
default_features = [col for col in ['Annual Income', 'Spending Score'] if col in numeric_cols]
if len(default_features) < 2:
    default_features = numeric_cols[:2]

features = st.multiselect(
    "Select Features for Clustering (Pick 2 for a 2D Scatter Plot)",
    numeric_cols,
    default=default_features
)

if len(features) >= 2:

    X = df[features]

    # =================================================
    # FEATURE SCALING
    # =================================================

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    st.success("Feature Scaling Completed")

    # =================================================
    # SIDEBAR HYPERPARAMETERS
    # =================================================

    st.sidebar.title("⚙️ Hyperparameters")

    n_components = st.sidebar.slider(
        "Number of Components (Clusters)",
        2, 10, 5  # 5 is optimal for Mall Customers
    )

    covariance_type = st.sidebar.selectbox(
        "Covariance Type",
        ["full", "tied", "diag", "spherical"]
    )

    # =================================================
    # GMM MODEL
    # =================================================

    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=42
    )

    clusters = model.fit_predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)

    # Append results to a display copy so we don't mutate original globally cached data unexpectedly
    df_clustered = df.copy()
    df_clustered["Cluster"] = clusters

    st.success("Gaussian Mixture Model Executed Successfully!")

    # =================================================
    # RESULTS
    # =================================================

    st.header("📋 Clustered Dataset Preview")
    st.dataframe(df_clustered.head())

    # =================================================
    # PROBABILITIES
    # =================================================

    st.header("📊 Soft Clustering Probabilities")
    prob_cols = [f"Cluster {i} Prob" for i in range(n_components)]
    prob_df = pd.DataFrame(probabilities, columns=prob_cols)
    st.dataframe(prob_df.head())

    # =================================================
    # DISTRIBUTION
    # =================================================

    st.header("📊 Cluster Population")

    fig3, ax3 = plt.subplots(figsize=(8, 4))
    sns.countplot(
        x=df_clustered["Cluster"],
        ax=ax3,
        palette="Purples"
    )
    ax3.set_title("Number of Customers assigned to each Cluster")
    st.pyplot(fig3)

    # =================================================
    # VISUALIZATION
    # =================================================

    if len(features) == 2:
        st.header("📍 Cluster Visualization (2D)")

        fig4, ax4 = plt.subplots(figsize=(10, 6))
        scatter = ax4.scatter(
            X.iloc[:, 0],
            X.iloc[:, 1],
            c=clusters,
            cmap="viridis",
            edgecolors='k',
            s=70
        )
        ax4.set_xlabel(features[0])
        ax4.set_ylabel(features[1])
        ax4.set_title(f"GMM Clusters Map ({features[0]} vs {features[1]})")
        
        # Add colorbar legend
        legend = ax4.legend(*scatter.legend_elements(), title="Clusters")
        ax4.add_artist(legend)
        
        st.pyplot(fig4)
    else:
        st.info("💡 Pro Tip: Select exactly 2 features in the Multiselect section above to unlock the 2D cluster visual map.")

    # =================================================
    # DOWNLOAD
    # =================================================

    csv = df_clustered.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Clustered Customer Profiles",
        data=csv,
        file_name="mall_customers_gmm_segments.csv",
        mime="text/csv"
    )

else:
    st.warning("Please select at least 2 numeric features to calculate clusters.")