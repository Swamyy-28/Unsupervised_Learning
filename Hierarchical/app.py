# =========================================================
# IMPORT LIBRARIES
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Hierarchical Clustering Dashboard",
    page_icon="🌳",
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
🌳 Hierarchical Clustering Dashboard
</div>

<div class='subtitle'>
Unsupervised Machine Learning Analysis
</div>
<br>
""", unsafe_allow_html=True)

# =========================================================
# FILE UPLOAD
# =========================================================

uploaded_file = st.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

# =========================================================
# MAIN APP
# =========================================================

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset Uploaded Successfully")

    # =====================================================
    # KPI CARDS
    # =====================================================

    col1,col2,col3,col4 = st.columns(4)

    metrics = [
        ("Rows", df.shape[0]),
        ("Columns", df.shape[1]),
        ("Missing", df.isnull().sum().sum()),
        ("Features", len(df.columns))
    ]

    for col,(title,value) in zip([col1,col2,col3,col4],metrics):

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
    # INFO
    # =====================================================

    st.header("📊 Dataset Information")
    st.write(df.dtypes)

    # =====================================================
    # MISSING VALUES
    # =====================================================

    st.header("❓ Missing Values")
    st.write(df.isnull().sum())

    # =====================================================
    # SUMMARY
    # =====================================================

    st.header("📈 Statistical Summary")
    st.write(df.describe())

    # =====================================================
    # NUMERIC COLUMNS
    # =====================================================

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    # =====================================================
    # HEATMAP
    # =====================================================

    st.header("🔥 Correlation Heatmap")

    fig1, ax1 = plt.subplots(figsize=(12,8))

    sns.heatmap(
        df[numeric_cols].corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax1
    )

    st.pyplot(fig1)

    # =====================================================
    # HISTOGRAM
    # =====================================================

    st.header("📉 Histogram")

    hist_col = st.selectbox(
        "Select Column",
        numeric_cols
    )

    fig2, ax2 = plt.subplots()

    sns.histplot(
        df[hist_col],
        kde=True,
        ax=ax2
    )

    st.pyplot(fig2)

    # =====================================================
    # FEATURE SELECTION
    # =====================================================

    st.header("🎯 Feature Selection")

    features = st.multiselect(
        "Select Features",
        numeric_cols,
        default=numeric_cols[:2]
    )

    if len(features) >= 2:

        X = df[features]

        # =================================================
        # SCALING
        # =================================================

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X)

        st.success(
            "Feature Scaling Completed"
        )

        # =================================================
        # DENDROGRAM
        # =================================================

        st.header("🌲 Dendrogram")

        linked = linkage(
            X_scaled,
            method="ward"
        )

        fig3, ax3 = plt.subplots(
            figsize=(12,6)
        )

        dendrogram(
            linked,
            ax=ax3
        )

        st.pyplot(fig3)

        # =================================================
        # SIDEBAR
        # =================================================

        st.sidebar.title(
            "⚙ Hyperparameters"
        )

        n_clusters = st.sidebar.slider(
            "Number of Clusters",
            2,
            10,
            3
        )

        linkage_method = st.sidebar.selectbox(
            "Linkage",
            ["ward","complete","average","single"]
        )

        # =================================================
        # CLUSTERING
        # =================================================

        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage_method
        )

        clusters = model.fit_predict(
            X_scaled
        )

        df["Cluster"] = clusters

        st.success(
            "Hierarchical Clustering Completed"
        )

        # =================================================
        # RESULTS
        # =================================================

        st.header("📋 Clustered Dataset")
        st.dataframe(df.head())

        # =================================================
        # DISTRIBUTION
        # =================================================

        st.header("📊 Cluster Distribution")

        fig4, ax4 = plt.subplots()

        sns.countplot(
            x=df["Cluster"],
            ax=ax4
        )

        st.pyplot(fig4)

        # =================================================
        # VISUALIZATION
        # =================================================

        if len(features) == 2:

            st.header(
                "📍 Cluster Visualization"
            )

            fig5, ax5 = plt.subplots(
                figsize=(10,6)
            )

            ax5.scatter(
                X.iloc[:,0],
                X.iloc[:,1],
                c=clusters
            )

            ax5.set_xlabel(features[0])
            ax5.set_ylabel(features[1])

            st.pyplot(fig5)

        # =================================================
        # DOWNLOAD
        # =================================================

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Clustered Dataset",
            csv,
            "hierarchical_clusters.csv",
            "text/csv"
        )