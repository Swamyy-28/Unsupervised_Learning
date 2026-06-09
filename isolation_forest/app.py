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
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Isolation Forest Anomaly Dashboard",
    page_icon="🛡️",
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
        #fef2f2 0%,
        #fff5f5 100%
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
    box-shadow:0px 4px 12px rgba(0,0,0,0.05);
}

.metric-title{
    color:gray;
    font-size:14px;
}

.metric-value{
    color:#dc2626;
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
🛡️ Isolation Forest Anomaly Dashboard
</div>

<div class='subtitle'>
Unsupervised Outlier & Anomaly Detection on the Breast Cancer Wisconsin Dataset
</div>
<br>
""", unsafe_allow_html=True)

# =========================================================
# AUTOMATIC DATA LOADING (Breast Cancer Dataset)
# =========================================================

@st.cache_data
def load_cancer_data():
    cancer = load_breast_cancer()
    df_loaded = pd.DataFrame(data=cancer.data, columns=cancer.feature_names)
    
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
    annot=False,  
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

st.header("🎯 Feature Selection for Isolation Forest")

features = st.multiselect(
    "Select Features to include in Isolation Tree Path-Length Evaluation",
    feature_cols,
    default=feature_cols  
)

if len(features) >= 2:

    X = df[features]

    # =================================================
    # FEATURE SCALING
    # =================================================

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    st.success("Feature Standard Scaling (Z-Score) Completed")

    # =================================================
    # SIDEBAR HYPERPARAMETERS
    # =================================================

    st.sidebar.title("⚙️ Hyperparameters")

    n_estimators = st.sidebar.slider(
        "Number of Trees",
        min_value=50, max_value=500, value=100, step=50,
        help="The number of isolation trees in the ensemble ensemble."
    )

    contamination = st.sidebar.slider(
        "Contamination Rate",
        min_value=0.01, max_value=0.50, value=0.10, step=0.01,
        help="The proportion of outliers expected in the data set. Used to define the decision threshold margin."
    )

    max_samples = st.sidebar.selectbox(
        "Max Samples per Tree",
        options=["auto", 128, 256, 512],
        index=0,
        help="The number of samples pulled from data to train each individual isolation tree."
    )

    # =================================================
    # ISOLATION FOREST MODEL
    # =================================================

    iso_forest = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples=max_samples,
        random_state=42
    )

    with st.spinner("Constructing ensemble isolation partition trees..."):
        # Fit model and predict
        # 1 = Normal/Inlier, -1 = Anomaly/Outlier
        predictions = iso_forest.fit_predict(X_scaled)
        anomaly_scores = iso_forest.decision_function(X_scaled)

    # Compile the outputs cleanly
    df_results = df.copy()
    df_results["Anomaly Score"] = anomaly_scores
    # Map raw model outputs into human readable tags
    df_results["Detection Label"] = ["Outlier" if p == -1 else "Inlier" for p in predictions]

    st.success("Isolation Forest Anomaly Assessment Executed Successfully!")

    # =================================================
    # RESULTS METRIC SECTION
    # =================================================

    st.header("📊 Anomaly Profiling Metrics")
    
    total_outliers = (predictions == -1).sum()
    total_inliers = (predictions == 1).sum()
    outlier_percentage = (total_outliers / len(predictions)) * 100

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.metric(label="Identified Outliers Count", value=int(total_outliers))
    with col_m2:
        st.metric(label="Identified Inliers Count", value=int(total_inliers))
    with col_m3:
        st.metric(label="Calculated Dataset Outlier Rate", value=f"{outlier_percentage:.2f}%")

    # =================================================
    # RESULTS DATA PREVIEW
    # =================================================

    st.header("📋 Processed Dataset Preview (With Metrics)")
    preview_cols = ["Diagnosis", "Anomaly Score", "Detection Label"] + features[:3]
    st.dataframe(df_results[preview_cols].head())
    
    st.info("💡 **Note on Scores**: Lower negative anomaly scores indicate points isolated closer to the root of trees (highly suspect anomalies). Higher positive scores denote deeply nested standard instances.")

    # =================================================
    # VISUALIZATION (PCA Space for Multi-Dimensional Plotting)
    # =================================================

    st.header("📍 2D Feature Outlier Projection Map")
    st.markdown("Evaluating multi-dimensional isolation limits across a projected 2-Component PCA frame vector space:")

    # Reduce dimensionality just for visual projection purposes
    pca = PCA(n_components=2, random_state=42)
    X_projected = pca.fit_transform(X_scaled)
    
    df_viz = pd.DataFrame(X_projected, columns=["PCA Component 1", "PCA Component 2"])
    df_viz["Detection Label"] = df_results["Detection Label"].values
    df_viz["Diagnosis"] = df_results["Diagnosis"].values

    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=df_viz,
        x="PCA Component 1",
        y="PCA Component 2",
        hue="Detection Label",
        style="Diagnosis",
        palette={"Inlier": "#10b981", "Outlier": "#ef4444"},
        edgecolor='k',
        s=70,
        ax=ax3
    )
    ax3.set_xlabel("Principal Component 1")
    ax3.set_ylabel("Principal Component 2")
    ax3.set_title(f"Isolation Space Boundaries (Assumed Contamination: {contamination * 100}%)")
    ax3.grid(linestyle='--', alpha=0.3)
    
    st.pyplot(fig3)

    # =================================================
    # DOWNLOAD
    # =================================================

    csv = df_results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Annotated Isolation Profiles",
        data=csv,
        file_name="cancer_isolation_forest_anomalies.csv",
        mime="text/csv"
    )

else:
    st.warning("Please select at least 2 features to assess cross-dimensional tree-isolation behavior.")