# =========================================================
# IMPORT LIBRARIES
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="K-Means Clustering Dashboard",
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
    height:50px;
    width:100%;
    font-size:16px;
    font-weight:bold;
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
📊 K-Means Clustering Dashboard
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

    # =====================================================
    # READ DATA
    # =====================================================

    df = pd.read_csv(uploaded_file)

    st.success("Dataset Uploaded Successfully")

    # =====================================================
    # KPI CARDS
    # =====================================================

    col1,col2,col3,col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class='metric-card'>
        <div class='metric-title'>Rows</div>
        <div class='metric-value'>{df.shape[0]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class='metric-card'>
        <div class='metric-title'>Columns</div>
        <div class='metric-value'>{df.shape[1]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class='metric-card'>
        <div class='metric-title'>Missing Values</div>
        <div class='metric-value'>{df.isnull().sum().sum()}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class='metric-card'>
        <div class='metric-title'>Features</div>
        <div class='metric-value'>{len(df.columns)}</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # =====================================================
    # DATASET PREVIEW
    # =====================================================

    st.header("📋 Dataset Preview")

    st.dataframe(df.head())

    # =====================================================
    # DATASET INFORMATION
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
    # CORRELATION HEATMAP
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
        "Select Features For Clustering",
        numeric_cols,
        default=numeric_cols[:2]
    )

    if len(features) >= 2:

        X = df[features]

        # =================================================
        # FEATURE SCALING
        # =================================================

        st.header("⚙️ Feature Scaling")

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X)

        st.success("Scaling Completed")

        # =================================================
        # ELBOW METHOD
        # =================================================

        st.header("📐 Elbow Method")

        wcss = []

        for i in range(1,11):

            model = KMeans(
                n_clusters=i,
                random_state=42,
                n_init=10
            )

            model.fit(X_scaled)

            wcss.append(
                model.inertia_
            )

        fig3, ax3 = plt.subplots()

        ax3.plot(
            range(1,11),
            wcss,
            marker="o"
        )

        ax3.set_xlabel(
            "Number of Clusters"
        )

        ax3.set_ylabel(
            "WCSS"
        )

        ax3.set_title(
            "Elbow Method"
        )

        st.pyplot(fig3)

        # =================================================
        # SIDEBAR
        # =================================================

        st.sidebar.title(
            "⚙️ Hyperparameters"
        )

        n_clusters = st.sidebar.slider(
            "Number of Clusters",
            2,
            10,
            3
        )

        # =================================================
        # K-MEANS CLUSTERING
        # =================================================

        st.header("🚀 K-Means Clustering")

        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10
        )

        clusters = kmeans.fit_predict(
            X_scaled
        )

        df["Cluster"] = clusters

        st.success(
            "Clustering Completed Successfully"
        )

        # =================================================
        # CLUSTERED DATASET
        # =================================================

        st.header("📋 Clustered Dataset")

        st.dataframe(df.head())

        # =================================================
        # CLUSTER DISTRIBUTION
        # =================================================

        st.header("📊 Cluster Distribution")

        fig4, ax4 = plt.subplots()

        sns.countplot(
            x=df["Cluster"],
            ax=ax4
        )

        ax4.set_title(
            "Cluster Distribution"
        )

        st.pyplot(fig4)

        # =================================================
        # CLUSTER CENTERS
        # =================================================

        st.header("🎯 Cluster Centers")

        centers = pd.DataFrame(
            kmeans.cluster_centers_,
            columns=features
        )

        st.dataframe(centers)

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

            scatter = ax5.scatter(
                X.iloc[:,0],
                X.iloc[:,1],
                c=clusters
            )

            ax5.scatter(
                kmeans.cluster_centers_[:,0],
                kmeans.cluster_centers_[:,1],
                s=300,
                marker="X",
                color="red"
            )

            ax5.set_xlabel(
                features[0]
            )

            ax5.set_ylabel(
                features[1]
            )

            ax5.set_title(
                "K-Means Clusters"
            )

            st.pyplot(fig5)

        # =================================================
        # DOWNLOAD DATASET
        # =================================================

        st.header(
            "⬇ Download Results"
        )

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Clustered Dataset",
            data=csv,
            file_name="clustered_dataset.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "Please select at least 2 numeric features."
        )