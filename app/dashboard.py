
import sys
import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import requests
from streamlit_lottie import st_lottie

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocess import load_data, preprocess_data
from src.isolation_forest import train_isolation_forest, predict_anomalies
from src.kmeans import train_kmeans
from src.decision_tree import train_decision_tree
from src.random_forest import train_random_forest
from src.pca import apply_pca

# Helper: Load Lottie
def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# Assets
lottie_security = load_lottieurl("https://lottie.host/80e9803b-6f81-4209-883a-4934dfde2d12/O3Xg8GqiB5.json") # Search Scan
lottie_server = load_lottieurl("https://lottie.host/4e5e485e-9e7c-4824-a131-7e3e0797378d/6Q86X2qX8d.json") # Server Pulse


# Page Config
st.set_page_config(
    page_title="Cyber Threat Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
# Custom CSS for Premium Glassmorphism Look
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        background: radial-gradient(circle at 10% 20%, #0c1015 0%, #000000 100%);
        font-family: 'Exo 2', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Exo 2', sans-serif !important;
        background: linear-gradient(90deg, #00ADB5, #00FFF5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    /* Glassmorphism Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(17, 25, 40, 0.75);
        backdrop-filter: blur(16px) saturate(180%);
        border-right: 1px solid rgba(255, 255, 255, 0.125);
    }
    
    /* Custom Buttons with Neon Glow */
    .stButton>button {
        background: linear-gradient(45deg, #00ADB5, #007B83);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
        box-shadow: 0 0 10px rgba(0, 173, 181, 0.3);
    }
    .stButton>button:hover {
        background: linear-gradient(45deg, #00FFF5, #00ADB5);
        box-shadow: 0 0 20px rgba(0, 255, 245, 0.6);
        transform: translateY(-2px);
    }

    /* Glass Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: scale(1.02);
        border-color: rgba(0, 173, 181, 0.5);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #00FFF5 !important;
        text-shadow: 0 0 10px rgba(0, 255, 245, 0.3);
    }
    
    /* Dataframes */
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(0,0,0,0.2);
        padding: 10px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 8px;
        color: #B0B0B0;
        border: none;
        transition: all 0.2s;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 173, 181, 0.2);
        color: #00FFF5;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)


# Sidebar
with st.sidebar:
    st.markdown("<h1 style='text-align: center; color: #00ADB5;'>🛡️ Cyber<br>Analyzer</h1>", unsafe_allow_html=True)
    st.markdown("---")
    menu = st.radio(
        "Navigation", 
        ["🏠 Home", "🔍 Deep Data Exploration", "🧠 Unsupervised Learning", "🤖 Supervised Learning", "ℹ️ About"],
    )
    st.markdown("---")
    st.markdown("### ⚙️ Data Settings")
    data_source = st.selectbox("Source", ["Use Demo Dataset", "Upload CSV"])

# Helper: Load Data
@st.cache_data
def get_data(source):
    if source == "Use Demo Dataset":
        try:
            # Try to load local data if available
            path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "KDDTrain+.txt"))
            # Loading only a subset for performance in demo
            if os.path.exists(path):
                df = pd.read_csv(path, header=None).head(5000) 
                return df
            else:
                return None
        except Exception as e:
            st.error(f"Error loading demo data: {e}")
            return None
    return None

df = None
if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload Network Log (CSV)", type=["csv", "txt"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file, header=None)
else:
    df = get_data("Use Demo Dataset")


# Initialize session state for models
if 'X_scaled' not in st.session_state and df is not None:
     with st.spinner("Initializing Data Engine..."):
        X_scaled, y, scaler = preprocess_data(df)
        st.session_state['X_scaled'] = X_scaled
        st.session_state['y'] = y
        st.session_state['scaler'] = scaler

# If df changes or is loaded make sure we have valid X_scaled
if df is not None:
    # We re-run preprocess only if not in state or if we suspect change. 
    # For simplicitly, let's just run it if we have df. 
    # In a real heavy app we would hash df.
    X_scaled, y, scaler = preprocess_data(df)


# --- HOME ---
if menu == "🏠 Home":
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.markdown("<h1 style='font-size: 3.5rem; margin-bottom: 0;'>Welcome to <br><span style='color:#00ADB5'>Cyber Threat Analyzer</span></h1>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: #B0B0B0; margin-top: 0;'>Next-Gen Intrusion Detection System</h3>", unsafe_allow_html=True)
        st.markdown("---")
        
        st.markdown("""
        <div style='font-size: 1.1rem; line-height: 1.6; color: #E0E0E0;'>
        Shield your infrastructure with state-of-the-art <b>Machine Learning</b>. 
        This platform provides real-time traffic analysis to detect abnormal behavior and classify complex cyber attacks including:
        
        <ul style='list-style-type: none; padding-left: 0; margin-top: 15px;'>
            <li style='margin-bottom: 8px;'>🛡️ <b>Anomaly Detection</b>: Zero-day threat identification</li>
            <li style='margin-bottom: 8px;'>🎯 <b>Attack Classification</b>: Precise threat categorization</li>
            <li style='margin-bottom: 8px;'>🔍 <b>Deep Forensics</b>: High-dimensional data visualization</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        if df is None:
            st.warning("⚠️ No data loaded. Please select 'Use Demo Dataset' in the sidebar.")
            
    with col2:
        if lottie_security:
            st_lottie(lottie_security, height=350, key="coding")
        else:
             st.image("https://images.unsplash.com/photo-1555949963-ff9fe0c870eb?auto=format&fit=crop&w=800&q=80")
             
    # Real-time Status Bar
    if df is not None:
        st.markdown("---")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("System Status", "ONLINE", delta="Stable")
        with c2:
            st.metric("Total Packets", f"{len(df):,}", delta="+120/sec")
        with c3:
            st.metric("Threat Level", "LOW", delta="-2%", delta_color="inverse")
        with c4:
             st.metric("Active Models", "4 Ready")


# --- EXPLORATION & MINING ---
elif menu == "🔍 Deep Data Exploration":
    st.title("🔍 Advanced Data Mining & Visualization")
    
    if df is not None:
        tab0, tab1, tab2, tab3 = st.tabs(["📄 Dataset Overview", "📉 Dimensionality Reduction", "🔗 Association Rules", "🧬 Feature Correlation"])
        
        # 0. DATASET OVERVIEW
        with tab0:
            st.subheader("Raw Traffic Data")
            st.dataframe(df.head(100), use_container_width=True)
            
            col_stat1, col_stat2 = st.columns(2)
            with col_stat1:
                st.markdown("#### 📊 Descriptive Statistics")
                st.dataframe(df.describe(), height=250, use_container_width=True)
            
            with col_stat2:
                st.markdown("#### 🎯 Class Distribution")
                label_col = df.columns[-1]
                dist = df[label_col].value_counts().reset_index()
                dist.columns = ["Type", "Count"]
                fig = px.pie(dist, names="Type", values="Count", hole=0.6, 
                             color_discrete_sequence=['#00ADB5', '#00FFF5', '#007B83', '#A6E3E9', '#71C9CE'])
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  font=dict(color="#FAFAFA"))
                st.plotly_chart(fig, use_container_width=True)
        
        # 1. VISUALIZATION LAB (PCA vs t-SNE)
        with tab1:
            st.subheader("High-Dimensional Visualization")
            col1, col2 = st.columns([1, 3])
            
            with col1:
                st.markdown("**Method Selection**")
                algo = st.radio("Algorithm", ["PCA (Fast)", "t-SNE (Detailed)"])
                
                if algo == "t-SNE (Detailed)":
                    st.warning("t-SNE is computationally intensive. Running on a subset (max 1000 samples).")
                    perplexity = st.slider("Perplexity", 5, 50, 30)
                
                if st.button("Project Data", key="viz_btn"):
                    with st.spinner(f"Running {algo}..."):
                        label = df[df.columns[-1]].values
                        subset_limit = 1000 if algo == "t-SNE (Detailed)" else 5000
                        X_viz = X_scaled[:subset_limit]
                        y_viz = label[:subset_limit]

                        if algo == "PCA (Fast)":
                            viz_df, explained = apply_pca(X_viz, n_components=3)
                            viz_df["Label"] = y_viz
                            st.session_state['viz_res'] = (viz_df, "PCA", explained)
                        else:
                            from src.tsne import apply_tsne
                            viz_df = apply_tsne(X_viz, perplexity=perplexity)
                            viz_df["Label"] = y_viz
                            st.session_state['viz_res'] = (viz_df, "t-SNE", None)
            
            with col2:
                if 'viz_res' in st.session_state:
                    viz_df, method, extra = st.session_state['viz_res']
                    
                    if method == "PCA":
                        st.caption(f"Explained Variance: {extra[0]:.2%} (PC1), {extra[1]:.2%} (PC2)")
                        x_col, y_col = "PC1", "PC2"
                    else:
                        st.caption("t-SNE attempts to preserve local neighborhood structure.")
                        x_col, y_col = "Dim1", "Dim2"
                        
                    fig = px.scatter(viz_df, x=x_col, y=y_col, color="Label",
                                     title=f"{method} Projection",
                                     color_discrete_sequence=['#00ADB5', '#FF2E63', '#F39C12', '#9B59B6'], # Neon palette
                                     template="plotly_dark", opacity=0.8)
                    fig.update_traces(marker=dict(size=6, line=dict(width=0.5, color='White')))
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, use_container_width=True)

        # 2. ASSOCIATION RULES
        with tab2:
            st.subheader("🔗 Pattern Discovery (Apriori)")
            st.markdown("Discover hidden relationships between network features using **Association Rule Mining**.")
            
            st.info("💡 Concept: 'If X occurs, then Y is likely to occur'.")
            
            col_rule1, col_rule2 = st.columns([1, 2])
            with col_rule1:
                min_sup = st.slider("Min Support", 0.01, 0.5, 0.05, help="Fraction of transactions that contain the itemset")
                min_conf = st.slider("Min Confidence", 0.1, 1.0, 0.5, help="Likelihood of consequent given antecedent")
                
                if st.button("Mine Rules", key="mine_btn"):
                    with st.spinner("Mining Frequent Patterns..."):
                        # For demo, we need boolean DF. X_scaled is float. 
                        # We used get_dummies in preprocess, but X_scaled is numpy array. 
                        # We need to reconstruct a boolean dataframe from the original categorical columns 
                        # OR binary-ize the scaled data (less accurate).
                        # BETTER: Convert original DF categoricals to One-Hot DF for mining.
                        
                        # Extract categorical part of original DF for mining + Label
                        cat_df = df.select_dtypes(include=['object']).copy()
                        # Limit size
                        cat_df = cat_df.head(2000)
                        
                        # One Hot
                        cat_onehot = pd.get_dummies(cat_df)
                        # Convert to boolean for mlxtend
                        cat_onehot = cat_onehot.astype(bool)
                        
                        from src.mining import mine_association_rules
                        rules = mine_association_rules(cat_onehot, min_support=min_sup, min_confidence=min_conf)
                        st.session_state['mining_res'] = rules
            
            with col_rule2:
                if 'mining_res' in st.session_state:
                    rules = st.session_state['mining_res']
                    if not rules.empty:
                        # Format for display
                        rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
                        rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
                        
                        st.write(f"Found **{len(rules)}** rules.")
                        st.dataframe(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10), use_container_width=True)
                        
                        # Scatter plot of rules
                        fig = px.scatter(rules, x="support", y="confidence", size="lift", color="lift",
                                         hover_name="antecedents", title="Rule Evaluation (Support vs Confidence)",
                                         color_continuous_scale="Viridis", template="plotly_dark")
                        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("No rules found with current thresholds. Try lowering Support.")
        
        # 3. FEATURE CORRELATION (Existing)
        with tab3:
            st.subheader("Feature Correlation")
            numeric_df = df.select_dtypes(include=[np.number])
            if not numeric_df.empty:
                corr = numeric_df.corr()
                fig_corr = px.imshow(corr, text_auto=False, aspect="auto", color_continuous_scale="Viridis", template="plotly_dark")
                fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.error("Please load data first.")


# --- Unsupervised ---
elif menu == "🧠 Unsupervised Learning":
# ... (Keep existing unsupervised but remove PCA from here as it moved)
    st.title("🧠 Anomaly Detection & Clustering")
    if df is not None:
         tab1, tab2 = st.tabs(["🌲 Isolation Forest", "💎 K-Means"])
         
         with tab1:
            st.subheader("Isolation Forest Anomaly Detection")
            col1, col2 = st.columns([1, 3])
            with col1:
                st.markdown("Detects outliers by randomly selecting a feature and then randomly selecting a split value.")
                if st.button("Run Analysis", key="iso_btn"):
                    with st.spinner("Detecting Anomalies..."):
                        model = train_isolation_forest(X_scaled)
                        preds = predict_anomalies(model, X_scaled)
                        res_df = pd.DataFrame({"Prediction": preds})
                        res_df["Status"] = res_df["Prediction"].map({1: "Normal", -1: "Anomaly"})
                        st.session_state['iso_res'] = res_df
            with col2:
                if 'iso_res' in st.session_state:
                    res_df = st.session_state['iso_res']
                    fig = px.histogram(res_df, x="Status", color="Status", 
                                       color_discrete_map={"Normal": "#00ADB5", "Anomaly": "#FF2E63"},
                                       title="Anomaly Distribution", template="plotly_dark")
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, use_container_width=True)

         with tab2:
            st.subheader("K-Means Clustering")
            k_val = st.slider("Number of Clusters (K)", 2, 8, 3)
            if st.button("Generate Clusters", key="kms_btn"):
                with st.spinner("Clustering Data..."):
                    model = train_kmeans(X_scaled, n_clusters=k_val)
                    labels = model.predict(X_scaled)
                    cluster_df = pd.DataFrame({"Cluster": labels})
                    label_col = df.columns[-1]
                    cluster_df["Actual_Type"] = df[label_col].values
                    st.session_state['kms_res'] = cluster_df
            if 'kms_res' in st.session_state:
                cluster_df = st.session_state['kms_res']
                fig = px.histogram(cluster_df, x="Cluster", color="Actual_Type", 
                                   title=f"Cluster Composition (K={k_val})", barmode='group', template="plotly_dark")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("Please load data first.")

# --- Supervised ---
elif menu == "🤖 Supervised Learning":
    st.title("🤖 Attack Classification Models")
    
    if df is not None:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("### Model Configuration")
            model_type = st.selectbox("Select Algorithm", ["Decision Tree", "Random Forest"])
            
            if st.button("Train & Evaluate", key="sup_btn"):
                with st.spinner("Training Model..."):
                    if model_type == "Decision Tree":
                        model, report, cm = train_decision_tree(X_scaled, y)
                    else:
                        model, report, cm = train_random_forest(X_scaled, y)
                    
                    st.session_state['sup_model'] = (model, report, cm, model_type)
        
        with col2:
            if 'sup_model' in st.session_state:
                model, report, cm, m_type = st.session_state['sup_model']
                
                # Metric Cards
                m1, m2, m3 = st.columns(3)
                m1.markdown(f"""
                <div class="metric-card">
                    <p>Accuracy</p>
                    <h2 style="color: #00FFF5;">{report['accuracy']:.2%}</h2>
                </div>
                """, unsafe_allow_html=True)
                
                m2.markdown(f"""
                <div class="metric-card">
                    <p>Precision</p>
                    <h2 style="color: #00FFF5;">{report['weighted avg']['precision']:.2f}</h2>
                </div>
                """, unsafe_allow_html=True)
                
                m3.markdown(f"""
                <div class="metric-card">
                    <p>Recall</p>
                    <h2 style="color: #00FFF5;">{report['weighted avg']['recall']:.2f}</h2>
                </div>
                """, unsafe_allow_html=True)
                
                # Confusion Matrix
                st.markdown("#### Confusion Matrix")
                fig = px.imshow(cm, text_auto=True, color_continuous_scale='RdBu_r', aspect="auto", template="plotly_dark")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
                
                # FEATURE IMPORTANCE (New)
                if m_type == "Random Forest":
                    st.markdown("### 🌟 Feature Importance")
                    importances = model.feature_importances_
                    # Recover feature names if possible or use indices
                    # feature_names = scaler.feature_names_in_ if hasattr(scaler, 'feature_names_in_') else [f"Feat {i}" for i in range(len(importances))]
                    # Since we don't have easy access to original OneHot column names here without passing them, we'll try a rough approch or generic names
                    # In a perfect world we pass column names from preprocess.
                    
                    feat_df = pd.DataFrame({"Feature ID": range(len(importances)), "Importance": importances})
                    feat_df = feat_df.sort_values(by="Importance", ascending=False).head(10)
                    
                    fig_imp = px.bar(feat_df, x="Importance", y="Feature ID", orientation='h',
                                     title="Top 10 Influential Features", color="Importance",
                                     color_continuous_scale="Viridis", template="plotly_dark")
                    fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis={'categoryorder':'total ascending'})
                    st.plotly_chart(fig_imp, use_container_width=True)

    else:
        st.error("Please load data first.")

# --- About ---
elif menu == "ℹ️ About":
    st.title("ℹ️ About This Project")
    
    st.markdown("""
    <div style='background-color: rgba(0, 173, 181, 0.1); padding: 20px; border-radius: 10px; border-left: 5px solid #00ADB5;'>
    <h3>🛡️ Cyber Threat Analyzer</h3>
    <p>This application demonstrates the power of <b>Data Mining</b> in the field of <b>Cybersecurity</b>. 
    It is built to analyze network traffic patterns, identify anomalies, and classify potential intrusions using state-of-the-art machine learning algorithms.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🚀 Technology Stack")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="metric-card">
            <h4>🐍 Python</h4>
            <p>Core Logic</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
         st.markdown("""
        <div class="metric-card">
            <h4>🧠 Scikit Learn</h4>
            <p>ML Engines</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
         st.markdown("""
        <div class="metric-card">
            <h4>📊 Plotly</h4>
            <p>Interactive Viz</p>
        </div>
        """, unsafe_allow_html=True)
    with c4:
         st.markdown("""
        <div class="metric-card">
            <h4>✨ Streamlit</h4>
            <p>UI Framework</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 👨‍💻 Development Team")
    
    col1, col2 = st.columns([1, 2])
    with col1:
         st.image("https://images.unsplash.com/photo-1534972195531-d756b9bfa9f2?fit=crop&w=400&h=400", width=200, caption="Lead Developer")
    with col2:
        st.subheader("CyberSec Enthusiast")
        st.write("Specializing in AI-driven security solutions. Passionate about making complex data mining algorithms accessible.")
        st.markdown("[GitHub](https://github.com) | [LinkedIn](https://linkedin.com) | [Email](mailto:user@example.com)")

    st.markdown("---")
    st.caption("© 2025 Cyber Threat Analyzer. All Rights Reserved. | v2.0.0")

