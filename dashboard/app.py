import os
import html

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# =========================================================
# SHOPPER SPECTRUM | RETAIL INSIGHT STUDIO
# Compatible with older Streamlit versions
# =========================================================
st.set_page_config(
    page_title="Shopper Spectrum | Retail Insight Studio",
    page_icon="🛍️",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PALETTE = {
    "navy": "#172B4D",
    "blue": "#3977B8",
    "teal": "#48A9A6",
    "violet": "#9B8AC4",
    "coral": "#E6A15A",
    "mint": "#78A88B",
    "paper": "#F4F7FB",
    "white": "#FFFFFF",
    "muted": "#738198",
    "line": "#E2E9F2",
}


# ---------------------- LOAD FILES ------------------------
@st.cache_resource
def load_models():
    model = joblib.load(os.path.join(BASE_DIR, "models/kmeans_customer_segmentation.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "models/rfm_scaler.pkl"))
    mapping = joblib.load(os.path.join(BASE_DIR, "models/customer_segment_mapping.pkl"))
    similarity = joblib.load(os.path.join(BASE_DIR, "models/product_similarity_matrix.pkl"))
    return model, scaler, mapping, similarity


@st.cache_data
def load_data():
    segments = pd.read_csv(os.path.join(BASE_DIR, "data/processed/customer_segments.csv"))
    evaluation = pd.read_csv(os.path.join(BASE_DIR, "outputs/model_evaluation_results.csv"))
    return segments, evaluation


try:
    kmeans, scaler, mapping, similarity = load_models()
    segments, evaluation = load_data()
except Exception as error:
    st.error("A required project file could not be loaded. Check the models and processed data folders.")
    st.exception(error)
    st.stop()


# ---------------------- VISUAL SYSTEM --------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Manrope', sans-serif;
    }
    .stApp { background: #F4F7FB; color: #172B4D; }
    [data-testid="stHeader"] { background: rgba(244,247,251,0.95); }
    [data-testid="stSidebar"] {
        background: #172B4D;
        border-right: 0;
    }
    [data-testid="stSidebar"] * { color: #F4F7FB !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: rgba(255,255,255,0.07);
        border-radius: 10px;
        padding: 8px 10px;
        margin: 4px 0;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(72,169,166,0.24);
    }
    h1, h2, h3 { color: #172B4D; letter-spacing: -0.6px; }
    h1 { font-weight: 800; }
    p, label { color: #52627A; }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E9F2;
        border-radius: 16px;
        padding: 17px 18px;
        box-shadow: 0 7px 22px rgba(23,43,77,0.06);
    }
    div[data-testid="stMetric"] label { color: #738198; font-weight: 700; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #172B4D; font-weight: 800;
    }
    .stButton > button {
        background: linear-gradient(100deg, #3977B8 0%, #48A9A6 100%);
        color: #FFFFFF;
        border: 0;
        border-radius: 11px;
        min-height: 44px;
        padding: 0.55rem 1.1rem;
        font-weight: 800;
        box-shadow: 0 7px 16px rgba(57,119,184,0.18);
    }
    .stButton > button:hover {
        color: #FFFFFF;
        border: 0;
        filter: brightness(1.04);
        box-shadow: 0 9px 20px rgba(57,119,184,0.26);
    }
    div[data-baseweb="select"] > div, div[data-testid="stNumberInput"] input {
        border-radius: 10px;
        background: #FFFFFF;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #E2E9F2;
        border-radius: 12px;
    }
    .brand-lockup {
        color: #FFFFFF;
        font-size: 1.3rem;
        font-weight: 800;
        line-height: 1.15;
        letter-spacing: -0.7px;
    }
    .brand-small {
        color: #9FB3CC;
        font-size: 0.68rem;
        letter-spacing: 1.7px;
        font-weight: 800;
        margin-top: 8px;
    }
    .topline {
        color: #48A9A6;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }
    .hero {
        background: linear-gradient(115deg, #172B4D 0%, #274C77 58%, #3977B8 100%);
        border-radius: 22px;
        padding: 30px 32px;
        margin: 2px 0 22px 0;
        box-shadow: 0 12px 28px rgba(23,43,77,0.14);
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: "S";
        position: absolute;
        right: 30px;
        top: -48px;
        font-size: 230px;
        line-height: 1;
        font-weight: 800;
        color: rgba(255,255,255,0.055);
    }
    .hero .eyebrow {
        color: #A9E1DA;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
    }
    .hero h1 {
        color: #FFFFFF;
        font-size: 2.25rem;
        font-weight: 800;
        margin: 8px 0 8px 0;
        line-height: 1.12;
    }
    .hero p {
        color: #D7E4F2;
        font-size: 0.96rem;
        max-width: 760px;
        margin: 0;
    }
    .section-tag {
        color: #48A9A6;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 1.8px;
        margin-bottom: 3px;
    }
    .section-title {
        color: #172B4D;
        font-size: 1.35rem;
        font-weight: 800;
        margin: 0 0 13px 0;
    }
    .tile {
        background: #FFFFFF;
        border: 1px solid #E2E9F2;
        border-radius: 15px;
        padding: 17px 18px;
        box-shadow: 0 6px 18px rgba(23,43,77,0.045);
        margin-bottom: 11px;
    }
    .tile-title {
        color: #172B4D;
        font-size: 0.96rem;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .tile-copy {
        color: #738198;
        font-size: 0.84rem;
        line-height: 1.5;
    }
    .result-panel {
        background: linear-gradient(110deg, #E7F4F3, #EEF2FB);
        border: 1px solid #CFE5E3;
        border-radius: 17px;
        padding: 21px 23px;
        margin-top: 15px;
    }
    .result-kicker {
        color: #3977B8;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 1.6px;
    }
    .result-main {
        color: #172B4D;
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: 5px;
    }
    .footnote {
        text-align: center;
        color: #98A4B5;
        font-size: 0.74rem;
        padding: 22px 0 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------- HELPERS ---------------------------
def hero(eyebrow, title, description):
    st.markdown(
        '<div class="hero">'
        '<div class="eyebrow">' + html.escape(eyebrow) + '</div>'
        '<h1>' + html.escape(title) + '</h1>'
        '<p>' + html.escape(description) + '</p>'
        '</div>',
        unsafe_allow_html=True
    )


def heading(tag, title):
    st.markdown(
        '<div class="section-tag">' + html.escape(tag) + '</div>'
        '<div class="section-title">' + html.escape(title) + '</div>',
        unsafe_allow_html=True
    )


def tile(title, copy):
    st.markdown(
        '<div class="tile"><div class="tile-title">' + title +
        '</div><div class="tile-copy">' + copy + '</div></div>',
        unsafe_allow_html=True
    )


def chart_style(fig, height=370):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Manrope, sans-serif", color=PALETTE["navy"]),
        margin=dict(l=15, r=15, t=30, b=15),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(gridcolor="#EDF1F6", zeroline=False),
    )
    return fig


# ---------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-lockup">🛍️ Shopper<br>Spectrum</div>'
        '<div class="brand-small">RETAIL INSIGHT STUDIO</div>',
        unsafe_allow_html=True
    )
    st.markdown("---")
    page = st.radio(
        "NAVIGATE",
        [
            "Project Overview",
            "Customer Segmentation",
            "Product Recommendations",
            "Model Evaluation"
        ]
    )
    st.markdown("---")
    st.caption("ANALYTICS ENGINE")
    st.caption("RFM  /  K-MEANS  /  COSINE SIMILARITY")
    st.markdown(
        '<div style="height:22px"></div><div class="brand-small">PROJECT PORTFOLIO • 2026</div>',
        unsafe_allow_html=True
    )


# =========================================================
# 01 | OVERVIEW
# =========================================================
if page == "Project Overview":
    hero(
        "E-COMMERCE INTELLIGENCE • CUSTOMER ANALYTICS",
        "Shopper Spectrum",
        "A retail insight studio for understanding customer value, identifying "
        "behavioural groups, and discovering products customers tend to buy alike."
    )

    customer_count = segments["CustomerID"].nunique()
    cluster_count = segments["Cluster"].nunique()
    product_count = similarity.shape[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("01  |  CUSTOMERS", f"{customer_count:,}")
    c2.metric("02  |  SEGMENTS", f"{cluster_count:,}")
    c3.metric("03  |  PRODUCTS", f"{product_count:,}")

    st.write("")
    left, right = st.columns([1.25, 0.85])

    with left:
        heading("THE CUSTOMER LANDSCAPE", "Who are your customers?")
        counts = (
            segments["Customer_Segment"].value_counts()
            .rename_axis("Customer Segment")
            .reset_index(name="Customers")
        )
        fig = px.pie(
            counts,
            names="Customer Segment",
            values="Customers",
            hole=0.62,
            color_discrete_sequence=[
                PALETTE["blue"], PALETTE["teal"], PALETTE["violet"],
                PALETTE["coral"], PALETTE["mint"]
            ]
        )
        fig.update_traces(
            textposition="outside",
            textinfo="percent+label",
            marker=dict(line=dict(color="#FFFFFF", width=3))
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(chart_style(fig, 430), use_container_width=True)

    with right:
        heading("INSIGHT WORKBENCH", "What this project delivers")
        tile("🧹  Clean retail data", "A prepared transaction dataset for reliable customer and product analysis.")
        tile("🧭  RFM customer profiles", "Customers described through recency, frequency, and monetary value.")
        tile("🎯  Behavioural segments", "K-Means groups customers with similar purchasing characteristics.")
        tile("🛍️  Product discovery", "Item-based recommendations ranked by purchase-pattern similarity.")
        tile("📐  Model diagnostics", "Clustering quality reviewed with standard evaluation metrics.")

    st.markdown(
        '<div class="footnote">SHOPPER SPECTRUM  •  TURNING TRANSACTIONS INTO RETAIL INSIGHTS</div>',
        unsafe_allow_html=True
    )


# =========================================================
# 02 | CUSTOMER SEGMENTATION
# =========================================================
elif page == "Customer Segmentation":
    hero(
        "CUSTOMER PROFILING • RFM PREDICTION",
        "Know your customer",
        "Enter three simple customer behaviour measures. The trained K-Means model "
        "will assign the closest customer segment."
    )

    input_col, explain_col = st.columns([1.05, 0.95])

    with input_col:
        heading("CUSTOMER PROFILE", "Build an RFM profile")
        st.markdown('<div class="tile-copy">Use positive values from a customer record.</div>', unsafe_allow_html=True)
        recency = st.number_input("🕒  Recency — days since last purchase", min_value=1, value=30, step=1)
        frequency = st.number_input("🔁  Frequency — number of transactions", min_value=1, value=5, step=1)
        monetary = st.number_input("💳  Monetary — total spending", min_value=0.01, value=500.0, step=10.0)

        predict_clicked = st.button("✦  REVEAL CUSTOMER SEGMENT", use_container_width=True)

    with explain_col:
        heading("THE RFM LENS", "Three signals. One profile.")
        tile("01  /  RECENCY", "How recently did the customer purchase? A lower number means a more recent visit.")
        tile("02  /  FREQUENCY", "How often does the customer buy? More transactions indicate repeat activity.")
        tile("03  /  MONETARY", "How much does the customer spend? Higher values indicate greater total spend.")

    if predict_clicked:
        input_data = pd.DataFrame(
            [[recency, frequency, monetary]],
            columns=["Recency", "Frequency", "Monetary"]
        )
        input_scaled = scaler.transform(np.log1p(input_data))
        cluster = int(kmeans.predict(input_scaled)[0])
        segment = mapping[cluster]

        st.markdown(
            '<div class="result-panel"><div class="result-kicker">YOUR CUSTOMER BELONGS TO</div>'
            '<div class="result-main">' + html.escape(str(segment)) + '</div>'
            '<div class="tile-copy">Cluster ID: ' + str(cluster) + '</div></div>',
            unsafe_allow_html=True
        )
        st.caption("This is a model-based segment prediction from the RFM values entered.")


# =========================================================
# 03 | PRODUCT RECOMMENDATIONS
# =========================================================
elif page == "Product Recommendations":
    hero(
        "PRODUCT DISCOVERY • ITEM-BASED FILTERING",
        "Find the next best product",
        "Select an item to surface five products with the strongest similarity "
        "based on customer purchase patterns."
    )

    heading("RECOMMENDATION ENGINE", "Choose a product to explore")
    product_list = similarity.columns.tolist()
    selected_product = st.selectbox("Search the product catalogue", product_list)

    if st.button("✦  FIND SIMILAR PRODUCTS"):
        scores = similarity[selected_product].drop(selected_product, errors="ignore")
        recommendations = scores.sort_values(ascending=False).head(5)

        result = pd.DataFrame({
            "Recommended Product": recommendations.index,
            "Similarity Score": recommendations.values
        })

        st.success("Your five product matches are ready.")
        result_col, chart_col = st.columns([1.05, 1])

        with result_col:
            heading("TOP MATCHES", "Recommended products")
            display_result = result.copy()
            display_result["Similarity Score"] = display_result["Similarity Score"].map(
                lambda value: round(float(value), 4)
            )
            st.dataframe(display_result, use_container_width=True)

        with chart_col:
            heading("MATCH STRENGTH", "Similarity ranking")
            plot_data = result.sort_values("Similarity Score", ascending=True)
            fig = px.bar(
                plot_data,
                x="Similarity Score",
                y="Recommended Product",
                orientation="h",
                color="Similarity Score",
                color_continuous_scale=["#DCEAF7", PALETTE["teal"], PALETTE["blue"]]
            )
            fig.update_layout(coloraxis_showscale=False, xaxis_title="Cosine similarity", yaxis_title="")
            st.plotly_chart(chart_style(fig, 390), use_container_width=True)

    st.caption("Higher cosine similarity indicates a closer relationship in the purchase-pattern data.")


# =========================================================
# 04 | MODEL EVALUATION
# =========================================================
elif page == "Model Evaluation":
    hero(
        "MODEL QUALITY • CLUSTERING DIAGNOSTICS",
        "Measure the model",
        "Review the evaluation results for the final customer segmentation model "
        "and understand what each metric tells us."
    )

    heading("EVALUATION SCORECARD", "Clustering performance")
    st.dataframe(evaluation, use_container_width=True)

    metric_lookup = {
        str(row["Metric"]).strip().lower(): row["Value"]
        for _, row in evaluation.iterrows()
    }

    def metric_value(keyword):
        for name, value in metric_lookup.items():
            if keyword in name:
                return value
        return None

    values = [
        ("Silhouette Score", metric_value("silhouette"), "Higher is generally better"),
        ("Davies-Bouldin", metric_value("davies"), "Lower is generally better"),
        ("Calinski-Harabasz", metric_value("calinski"), "Higher is generally better"),
        ("Cluster Count", metric_value("number of clusters"), "Final K-Means groups"),
    ]

    cols = st.columns(4)
    for col, (label, value, note) in zip(cols, values):
        col.metric(label, str(value) if value is not None else "N/A", help=note)

    st.write("")
    heading("METRIC FIELD GUIDE", "How to read this scorecard")
    g1, g2, g3 = st.columns(3)
    with g1:
        tile("🎯  Silhouette", "Measures how well-separated the clusters are. Values closer to 1 generally indicate clearer separation.")
    with g2:
        tile("📐  Davies-Bouldin", "Compares similarity between clusters. Lower scores generally indicate more distinct groups.")
    with g3:
        tile("📊  Calinski-Harabasz", "Compares between-cluster separation with within-cluster dispersion. Higher scores generally indicate stronger structure.")


# ---------------------- FOOTER ----------------------------
st.markdown(
    '<div class="footnote">SHOPPER SPECTRUM  •  RETAIL INSIGHT STUDIO  •  PYTHON + STREAMLIT + PLOTLY</div>',
    unsafe_allow_html=True
)
