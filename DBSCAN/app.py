# =========================================================
# IMPORT LIBRARIES
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="DBSCAN Clustering Dashboard",
    page_icon="📊",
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
📊 DBSCAN Clustering Dashboard
</div>

<div class='subtitle'>
Density Based Spatial Clustering Analysis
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

    for col,(title,value) in zip(
        [col1,col2,col3,col4],
        metrics
    ):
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

    st.write("Shape :", df.shape)
    st.write(df.dtypes)

    # =====================================================
    # MISSING VALUES
    # =====================================================

    st.header("❓ Missing Values")
    st.write(df.isnull().sum())

    # =====================================================
    # STATISTICAL SUMMARY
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

    fig1, ax1 = plt.subplots(
        figsize=(12,8)
    )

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
        # FEATURE SCALING
        # =================================================

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X)

        st.success(
            "Feature Scaling Completed"
        )

        # =================================================
        # SIDEBAR PARAMETERS
        # =================================================

        st.sidebar.title(
            "⚙ Hyperparameters"
        )

        eps = st.sidebar.slider(
            "EPS",
            0.1,
            5.0,
            0.5,
            0.1
        )

        min_samples = st.sidebar.slider(
            "Min Samples",
            2,
            20,
            5
        )

        # =================================================
        # DBSCAN
        # =================================================

        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        clusters = model.fit_predict(
            X_scaled
        )

        df["Cluster"] = clusters

        st.success(
            "DBSCAN Clustering Completed"
        )

        # =================================================
        # CLUSTER COUNTS
        # =================================================

        st.header(
            "📊 Cluster Distribution"
        )

        st.write(
            df["Cluster"].value_counts()
        )

        # =================================================
        # RESULTS
        # =================================================

        st.header(
            "📋 Clustered Dataset"
        )

        st.dataframe(df.head())

        # =================================================
        # VISUALIZATION
        # =================================================

        if len(features) == 2:

            st.header(
                "📍 Cluster Visualization"
            )

            fig3, ax3 = plt.subplots(
                figsize=(10,6)
            )

            ax3.scatter(
                X.iloc[:,0],
                X.iloc[:,1],
                c=clusters
            )

            ax3.set_xlabel(
                features[0]
            )

            ax3.set_ylabel(
                features[1]
            )

            ax3.set_title(
                "DBSCAN Clusters"
            )

            st.pyplot(fig3)

        # =================================================
        # DOWNLOAD
        # =================================================

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Clustered Dataset",
            csv,
            "dbscan_clusters.csv",
            "text/csv"
        )

    else:

        st.warning(
            "Please select at least 2 features."
        )