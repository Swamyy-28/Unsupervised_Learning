# =========================================================
# IMPORT LIBRARIES
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="PCA Dimensionality Dashboard",
    page_icon="🍷",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp{
    background-color:#fffcf7;
}

[data-testid="stSidebar"]{
    background:linear-gradient(
        180deg,
        #ffd3d3 0%,
        #fff0f0 100%
    );
}

.title{
    text-align:center;
    color:#991b1b;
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
    color:#b91c1c;
    font-size:30px;
    font-weight:bold;
}

.stButton > button{
    background:#991b1b;
    color:white;
    border:none;
    border-radius:10px;
}

h1,h2,h3{
    color:#7f1d1d;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class='title'>
🍷 PCA Dimensionality Dashboard
</div>

<div class='subtitle'>
Principal Component Analysis on the Classic Wine Cultivars Dataset
</div>
<br>
""", unsafe_allow_html=True)

# =========================================================
# AUTOMATIC DATA LOADING (Wine Dataset)
# =========================================================

@st.cache_data
def load_wine_data():
    # Load from sklearn and convert to clean DataFrame
    wine = load_wine()
    df_loaded = pd.DataFrame(data=wine.data, columns=wine.feature_names)
    
    # Map target numbers to actual cultivar categories for clear interpretation
    target_map = {0: 'Cultivar 1', 1: 'Cultivar 2', 2: 'Cultivar 3'}
    df_loaded['Wine Class'] = [target_map[t] for t in wine.target]
    return df_loaded

try:
    df = load_wine_data()
    st.success("Wine Cultivars Dataset Loaded Successfully!")
except Exception as e:
    st.error(f"Error loading data from source: {e}")
    st.stop()

# =====================================================
# KPI CARDS
# =====================================================

col1, col2, col3, col4 = st.columns(4)

# Separate target column from features for standard shapes
feature_cols = [c for c in df.columns if c != 'Wine Class']

metrics = [
    ("Rows (Samples)", df.shape[0]),
    ("Total Columns", df.shape[1]),
    ("Missing Values", df.isnull().sum().sum()),
    ("Numerical Features", len(feature_cols))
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
# HEATMAP
# =====================================================

st.header("🔥 Correlation Heatmap")

fig1, ax1 = plt.subplots(figsize=(12, 8))
sns.heatmap(
    df[feature_cols].corr(),
    annot=True,
    cmap="RdBu_r",
    ax=ax1,
    fmt=".2f",
    vmin=-1, vmax=1
)
st.pyplot(fig1)

# =====================================================
# HISTOGRAM
# =====================================================

st.header("📉 Histogram Analysis")

hist_col = st.selectbox(
    "Select Feature to View Distribution across Wine Classes",
    feature_cols,
    index=0
)

fig2, ax2 = plt.subplots(figsize=(8, 4))
sns.histplot(
    data=df,
    x=hist_col,
    hue='Wine Class',
    kde=True,
    ax=ax2,
    multiple="stack",
    palette="Set1"
)
st.pyplot(fig2)

# =====================================================
# FEATURE SELECTION
# =====================================================

st.header("🎯 Feature Selection for PCA")

features = st.multiselect(
    "Select Features to include in Principal Component Evaluation",
    feature_cols,
    default=feature_cols  # Defaults to all features, standard for PCA
)

if len(features) >= 2:

    X = df[features]

    # =================================================
    # FEATURE SCALING (Crucial for PCA)
    # =================================================

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    st.success("Feature Standard Scaling (Z-Score) Completed")

    # =================================================
    # SIDEBAR HYPERPARAMETERS
    # =================================================

    st.sidebar.title("⚙️ Hyperparameters")

    # Limit max components to chosen features
    max_components = min(len(features), 10)
    
    n_components = st.sidebar.slider(
        "Number of Principal Components",
        2, max_components, min(3, max_components)
    )

    whiten = st.sidebar.checkbox(
        "Whiten Components",
        value=False,
        help="Uncorrelates components and scales them to unit variance. Useful for downstream ML models."
    )

    # =================================================
    # PCA MODEL
    # =================================================

    pca = PCA(
        n_components=n_components,
        whiten=whiten,
        random_state=42
    )

    X_pca = pca.fit_transform(X_scaled)

    # Generate labels dynamically
    pc_cols = [f"PC{i+1}" for i in range(n_components)]
    df_pca = pd.DataFrame(X_pca, columns=pc_cols)
    df_pca["Wine Class"] = df["Wine Class"].values

    st.success("Principal Component Analysis Executed Successfully!")

    # =================================================
    # RESULTS
    # =================================================

    st.header("📋 Transformed Component Dataset Preview")
    st.dataframe(df_pca.head())

    # =================================================
    # EXPLAINED VARIANCE RATIO
    # =================================================

    st.header("📊 Variance Explanation Breakdown")
    
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)

    variance_df = pd.DataFrame({
        "Individual Explained Variance": [f"{v*100:.2f}%" for v in explained_variance],
        "Cumulative Explained Variance": [f"{c*100:.2f}%" for c in cumulative_variance]
    }, index=pc_cols)
    
    st.dataframe(variance_df)

    # Scree Plot Visualization
    st.subheader("📈 Scree Plot (Variance Explained per Component)")
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    
    ax3.bar(pc_cols, explained_variance * 100, color="#b91c1c", alpha=0.7, label="Individual")
    ax3.plot(pc_cols, cumulative_variance * 100, color="#7f1d1d", marker="o", linewidth=2, label="Cumulative")
    
    ax3.set_ylabel("Percentage of Variance Explained (%)")
    ax3.set_xlabel("Principal Components")
    ax3.set_ylim(0, 105)
    ax3.legend(loc="center right")
    ax3.grid(axis='y', linestyle='--', alpha=0.5)
    
    st.pyplot(fig3)

    # =================================================
    # VISUALIZATION
    # =================================================

    st.header("📍 2D Component Projection Map")

    fig4, ax4 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=df_pca,
        x="PC1",
        y="PC2",
        hue="Wine Class",
        palette="Set1",
        edgecolor='k',
        s=80,
        ax=ax4
    )
    ax4.set_xlabel(f"PC1 ({explained_variance[0]*100:.1f}% Variance)")
    ax4.set_ylabel(f"PC2 ({explained_variance[1]*100:.1f}% Variance)")
    ax4.set_title("First Two Principal Components Spatial Separation")
    ax4.grid(linestyle='--', alpha=0.3)
    
    st.pyplot(fig4)

    # =================================================
    # DOWNLOAD
    # =================================================A

    csv = df_pca.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Transformed Component Profiles",
        data=csv,
        file_name="wine_pca_dimensions.csv",
        mime="text/csv"
    )

else:
    st.warning("Please select at least 2 features to build your principal component space.")