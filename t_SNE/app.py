# =========================================================
# IMPORT LIBRARIES
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="t-SNE Manifold Embedded Dashboard",
    page_icon="🧬",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp{
    background-color:#f7f9fc;
}

[data-testid="stSidebar"]{
    background:linear-gradient(
        180deg,
        #e0f2fe 0%,
        #f0f9ff 100%
    );
}

.title{
    text-align:center;
    color:#0369a1;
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
    box-shadow:0px 4px 12px rgba(0,0,0,0.05);
}

.metric-title{
    color:gray;
    font-size:14px;
}

.metric-value{
    color:#0284c7;
    font-size:30px;
    font-weight:bold;
}

.stButton > button{
    background:#0369a1;
    color:white;
    border:none;
    border-radius:10px;
}

h1,h2,h3{
    color:#0c4a6e;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class='title'>
🧬 t-SNE Dimensionality Dashboard
</div>

<div class='subtitle'>
t-Distributed Stochastic Neighbor Embedding on the Breast Cancer Wisconsin Dataset
</div>
<br>
""", unsafe_allow_html=True)

# =========================================================
# AUTOMATIC DATA LOADING (Breast Cancer Dataset)
# =========================================================

@st.cache_data
def load_cancer_data():
    # Load from sklearn and convert to clean DataFrame
    cancer = load_breast_cancer()
    df_loaded = pd.DataFrame(data=cancer.data, columns=cancer.feature_names)
    
    # Map target numbers to actual diagnostic categories for clear interpretation
    target_map = {0: 'Malignant', 1: 'Benign'}
    df_loaded['Diagnosis'] = [target_map[t] for t in cancer.target]
    return df_loaded

try:
    df = load_cancer_data()
    st.success("Breast Cancer Wisconsin Dataset Loaded Successfully!")
except Exception as e:
    st.error(f"Error loading data from source: {e}")
    st.stop()

# =====================================================
# KPI CARDS
# =====================================================

col1, col2, col3, col4 = st.columns(4)

# Separate target column from features for standard shapes
feature_cols = [c for c in df.columns if c != 'Diagnosis']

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

fig1, ax1 = plt.subplots(figsize=(14, 10))
sns.heatmap(
    df[feature_cols].corr(),
    annot=False,  # Set to False due to the larger number of features (30)
    cmap="RdBu_r",
    ax=ax1,
    vmin=-1, vmax=1
)
st.pyplot(fig1)

# =====================================================
# HISTOGRAM
# =====================================================

st.header("📉 Histogram Analysis")

hist_col = st.selectbox(
    "Select Feature to View Distribution across Diagnostic Classes",
    feature_cols,
    index=0
)

fig2, ax2 = plt.subplots(figsize=(8, 4))
sns.histplot(
    data=df,
    x=hist_col,
    hue='Diagnosis',
    kde=True,
    ax=ax2,
    multiple="stack",
    palette="Set1"
)
st.pyplot(fig2)

# =====================================================
# FEATURE SELECTION
# =====================================================

st.header("🎯 Feature Selection for t-SNE")

features = st.multiselect(
    "Select Features to include in Non-linear Manifold Embedding Evaluation",
    feature_cols,
    default=feature_cols  # Defaults to all features, standard for manifold spaces
)

if len(features) >= 2:

    X = df[features]

    # =================================================
    # FEATURE SCALING (Crucial for distance calculations in t-SNE)
    # =================================================

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    st.success("Feature Standard Scaling (Z-Score) Completed")

    # =================================================
    # SIDEBAR HYPERPARAMETERS
    # =================================================

    st.sidebar.title("⚙️ Hyperparameters")

    perplexity = st.sidebar.slider(
        "Perplexity",
        min_value=5, max_value=50, value=30, step=1,
        help="Loosely translates to the number of expected nearest neighbors. Balance local vs global structure."
    )

    learning_rate = st.sidebar.slider(
        "Learning Rate",
        min_value=10, max_value=1000, value=200, step=10,
        help="The learning rate for manifold optimization. Too high makes data look like a ball; too low catches data in local minima."
    )

    n_iter = st.sidebar.slider(
        "Max Iterations",
        min_value=250, max_value=2000, value=1000, step=250,
        help="Maximum number of optimization iterations for the algorithm."
    )

    # =================================================
    # t-SNE MODEL
    # =================================================

    # Only running standard 2D embedding space setup
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate=learning_rate,
        max_iter=n_iter,
        random_state=42
    )

    with st.spinner("Executing non-linear t-SNE optimization routine..."):
        X_tsne = tsne.fit_transform(X_scaled)

    tsne_cols = ["t-SNE Dimension 1", "t-SNE Dimension 2"]
    df_tsne = pd.DataFrame(X_tsne, columns=tsne_cols)
    df_tsne["Diagnosis"] = df["Diagnosis"].values

    st.success("t-SNE Manifold Transformation Executed Successfully!")

    # =================================================
    # RESULTS
    # =================================================

    st.header("📋 Transformed Component Dataset Preview")
    st.dataframe(df_tsne.head())

    # =================================================
    # DIVERGENCE METRICS NOTE
    # =================================================

    st.header("📊 Optimization Convergence Stats")
    
    divergence_df = pd.DataFrame({
        "Metric Attribute": ["Kullback-Leibler (KL) Divergence"],
        "Final Optimized Value": [f"{tsne.kl_divergence_:.4f}"]
    })
    
    st.dataframe(divergence_df)
    st.info("💡 **Note on t-SNE**: Unlike PCA, t-SNE does not have an 'explained variance' metric because it preserves local neighborhoods rather than global variance orientation matrix axes.")

    # =================================================
    # VISUALIZATION
    # =================================================

    st.header("📍 2D Manifold Projection Map")

    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=df_tsne,
        x="t-SNE Dimension 1",
        y="t-SNE Dimension 2",
        hue="Diagnosis",
        palette="Set1",
        edgecolor='k',
        s=60,
        ax=ax3
    )
    ax3.set_xlabel("t-SNE Dimension 1")
    ax3.set_ylabel("t-SNE Dimension 2")
    ax3.set_title(f"Non-linear Manifold Separation (Perplexity: {perplexity})")
    ax3.grid(linestyle='--', alpha=0.3)
    
    st.pyplot(fig3)

    # =================================================
    # DOWNLOAD
    # =================================================

    csv = df_tsne.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Transformed Component Profiles",
        data=csv,
        file_name="cancer_tsne_dimensions.csv",
        mime="text/csv"
    )

else:
    st.warning("Please select at least 2 features to build your non-linear manifold space.")