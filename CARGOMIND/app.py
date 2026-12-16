"""
CARGOMIND – Intelligent Freight Forecasting System
A professional Streamlit dashboard for freight demand prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import joblib

from model import load_model, predict_demand, train_model, FEATURE_COLS
from dataset import save_dataset, ORIGINS, DESTINATIONS, WEATHER_CONDITIONS, TRAFFIC_LEVELS
from ai_assistant import get_ai_response, explain_prediction

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="CARGOMIND | Intelligent Freight Forecasting",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- Custom CSS --------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(160deg, #0a0f1c 0%, #0d1b2a 40%, #0a1628 100%);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1324 0%, #0f1c30 100%);
        border-right: 1px solid #1e3a5f;
    }

    [data-testid="stSidebar"] * {
        color: #e0f2fe !important;
    }

    /* Cards */
    .metric-card {
        background: linear-gradient(145deg, #111827 0%, #1e293b 100%);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: 0 8px 32px rgba(0, 180, 255, 0.08);
        transition: transform 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-3px);
        border-color: #00d4ff;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        font-weight: 500;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }

    .metric-value {
        font-size: 1.9rem;
        font-weight: 700;
        color: #00d4ff;
        margin-top: 6px;
    }

    .brand-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00d4ff, #3b82f6, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }

    .brand-tagline {
        color: #64748b;
        font-size: 1.05rem;
        margin-top: -8px;
    }

    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #e0f2fe;
        border-left: 4px solid #00d4ff;
        padding-left: 12px;
        margin: 24px 0 16px 0;
    }

    .prediction-box {
        background: linear-gradient(135deg, #0c4a6e 0%, #164e63 50%, #0e7490 100%);
        border-radius: 18px;
        padding: 28px;
        text-align: center;
        border: 1px solid #22d3ee;
        box-shadow: 0 0 40px rgba(0, 212, 255, 0.25);
    }

    .prediction-value {
        font-size: 3rem;
        font-weight: 800;
        color: #ffffff;
    }

    .stButton > button {
        background: linear-gradient(90deg, #0284c7, #06b6d4);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.2s;
    }

    .stButton > button:hover {
        background: linear-gradient(90deg, #06b6d4, #22d3ee);
        box-shadow: 0 0 20px rgba(0, 212, 255, 0.4);
        transform: scale(1.02);
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #111827, #1e293b);
        border: 1px solid #1e3a5f;
        border-radius: 14px;
        padding: 16px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background: #1e293b;
        border-radius: 8px;
        color: #94a3b8;
        padding: 8px 18px;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #0284c7, #06b6d4) !important;
        color: white !important;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# -------------------- Data Loading --------------------
@st.cache_data
def load_data():
    path = Path("freight_data.csv")
    if not path.exists():
        save_dataset()
    return pd.read_csv(path)


@st.cache_resource
def get_model_artifacts():
    return load_model()


def ensure_model_ready():
    model_path = Path("models/freight_rf_model.joblib")
    if not model_path.exists():
        with st.spinner("Training Random Forest model for the first time..."):
            train_model()
    return get_model_artifacts()


# -------------------- Sidebar --------------------
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🚛 CARGOMIND")
        st.caption("Smarter Logistics, Intelligent Predictions")
        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "🏠 Home Dashboard",
                "🔮 Freight Prediction",
                "📊 Dataset Explorer",
                "📈 Analytics",
                "🧠 Model Performance",
                "🤖 CARGOMIND AI"
            ],
            label_visibility="collapsed"
        )

        st.markdown("---")
        st.markdown("#### About")
        st.info(
            "CARGOMIND uses **Random Forest Regression** to forecast freight demand "
            "from synthetic historical transportation data.\n\n"
            "Data is 100% synthetic – generated for educational purposes."
        )

        st.markdown("---")
        st.caption("© 2025 CARGOMIND Mini Project")

    return page


# -------------------- Home Dashboard --------------------
def page_home(df, metrics):
    st.markdown('<p class="brand-title">CARGOMIND</p>', unsafe_allow_html=True)
    st.markdown('<p class="brand-tagline">Intelligent Freight Forecasting System Using Machine Learning</p>', unsafe_allow_html=True)
    st.markdown("")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Shipments</div>
            <div class="metric-value">{len(df):,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Avg Freight Demand</div>
            <div class="metric-value">{df['freight_demand'].mean():.1f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Avg Distance (km)</div>
            <div class="metric-value">{df['distance_km'].mean():.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model R² Score</div>
            <div class="metric-value">{metrics['r2']:.3f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Trends
    st.markdown('<div class="section-header">Freight Demand Trends</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        fig = px.histogram(
            df, x="freight_demand", nbins=40,
            title="Distribution of Freight Demand",
            color_discrete_sequence=["#00d4ff"]
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.6)",
            font_color="#e2e8f0",
            title_font_color="#94a3b8"
        )
        st.plotly_chart(fig, width='stretch')

    with c2:
        top_routes = (
            df.groupby(["origin", "destination"])["freight_demand"]
            .mean()
            .reset_index()
            .sort_values("freight_demand", ascending=False)
            .head(10)
        )
        top_routes["route"] = top_routes["origin"] + " → " + top_routes["destination"]

        fig2 = px.bar(
            top_routes, x="freight_demand", y="route",
            orientation="h",
            title="Top 10 Routes by Avg Demand",
            color="freight_demand",
            color_continuous_scale=px.colors.sequential.Teal
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.6)",
            font_color="#e2e8f0",
            title_font_color="#94a3b8",
            showlegend=False
        )
        st.plotly_chart(fig2, width='stretch')

    # Quick stats
    st.markdown('<div class="section-header">Quick Insights</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Max Demand", f"{df['freight_demand'].max():.1f}")
    c2.metric("Min Demand", f"{df['freight_demand'].min():.1f}")
    c3.metric("Unique Routes", df.groupby(["origin", "destination"]).ngroups)


# -------------------- Prediction Page --------------------
def page_prediction():
    st.markdown('<div class="section-header">🔮 Freight Demand Prediction</div>', unsafe_allow_html=True)
    st.write("Enter shipment details below. The **Random Forest** model will predict freight demand.")

    col1, col2 = st.columns(2)

    with col1:
        origin = st.selectbox("Origin City", ORIGINS)
        destination = st.selectbox(
            "Destination City",
            [d for d in DESTINATIONS if d != origin]
        )
        distance = st.number_input("Distance (km)", min_value=50, max_value=3000, value=850, step=10)
        weight = st.number_input("Shipment Weight (tons)", min_value=0.5, max_value=40.0, value=12.0, step=0.5)

    with col2:
        fuel = st.number_input("Fuel Price (₹/litre)", min_value=70.0, max_value=130.0, value=98.5, step=0.5)
        weather = st.selectbox("Weather Condition", WEATHER_CONDITIONS)
        traffic = st.selectbox("Traffic Level", TRAFFIC_LEVELS)

    st.markdown("")

    if st.button("🚀 Predict Freight Demand", width='stretch'):
        with st.spinner("Running Random Forest prediction..."):
            pred = predict_demand(
                origin=origin,
                destination=destination,
                distance_km=distance,
                weight_tons=weight,
                fuel_price=fuel,
                weather=weather,
                traffic=traffic
            )

        st.markdown(f"""
        <div class="prediction-box">
            <div style="color:#a5f3fc; font-size:1rem; margin-bottom:8px;">Predicted Freight Demand</div>
            <div class="prediction-value">{pred}</div>
            <div style="color:#e0f2fe; margin-top:8px;">units (synthetic scale)</div>
        </div>
        """, unsafe_allow_html=True)

        st.session_state["last_prediction"] = {
            "origin": origin, "destination": destination,
            "distance": distance, "weight": weight,
            "fuel": fuel, "weather": weather,
            "traffic": traffic, "prediction": pred
        }

        # AI Explanation
        with st.expander("🤖 AI Explanation of this Prediction", expanded=True):
            explanation = explain_prediction(
                origin, destination, distance, weight, fuel, weather, traffic, pred
            )
            st.markdown(explanation)


# -------------------- Dataset Explorer --------------------
def page_dataset(df):
    st.markdown('<div class="section-header">📊 Dataset Explorer</div>', unsafe_allow_html=True)
    st.info("⚠️ This is a **synthetic dataset** generated for educational purposes only.")

    # Filters
    c1, c2, c3 = st.columns(3)
    with c1:
        origin_filter = st.multiselect("Filter Origin", options=sorted(df["origin"].unique()))
    with c2:
        dest_filter = st.multiselect("Filter Destination", options=sorted(df["destination"].unique()))
    with c3:
        weather_filter = st.multiselect("Filter Weather", options=sorted(df["weather"].unique()))

    filtered = df.copy()
    if origin_filter:
        filtered = filtered[filtered["origin"].isin(origin_filter)]
    if dest_filter:
        filtered = filtered[filtered["destination"].isin(dest_filter)]
    if weather_filter:
        filtered = filtered[filtered["weather"].isin(weather_filter)]

    st.dataframe(filtered, width='stretch', height=400)

    st.markdown("#### Statistical Summary")
    st.dataframe(filtered.describe().round(2), width='stretch')


# -------------------- Analytics --------------------
def page_analytics(df):
    st.markdown('<div class="section-header">📈 Analytics & Insights</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Destination Demand", "Distance vs Demand",
        "Weight vs Demand", "Weather & Traffic"
    ])

    with tab1:
        dest_demand = df.groupby("destination")["freight_demand"].mean().reset_index().sort_values("freight_demand", ascending=False)
        fig = px.bar(
            dest_demand, x="destination", y="freight_demand",
            title="Average Freight Demand by Destination",
            color="freight_demand", color_continuous_scale=px.colors.sequential.Teal
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)", font_color="#e2e8f0")
        st.plotly_chart(fig, width='stretch')

    with tab2:
        fig = px.scatter(
            df.sample(min(800, len(df))), x="distance_km", y="freight_demand",
            color="traffic", title="Distance vs Freight Demand",
            opacity=0.7, color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)", font_color="#e2e8f0")
        st.plotly_chart(fig, width='stretch')

    with tab3:
        fig = px.scatter(
            df.sample(min(800, len(df))), x="weight_tons", y="freight_demand",
            color="weather", title="Weight vs Freight Demand",
            opacity=0.7, color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)", font_color="#e2e8f0")
        st.plotly_chart(fig, width='stretch')

    with tab4:
        c1, c2 = st.columns(2)
        with c1:
            weather_avg = df.groupby("weather")["freight_demand"].mean().reset_index()
            fig = px.pie(weather_avg, names="weather", values="freight_demand",
                         title="Demand Share by Weather", hole=0.4,
                         color_discrete_sequence=px.colors.sequential.Teal)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0")
            st.plotly_chart(fig, width='stretch')

        with c2:
            traffic_avg = df.groupby("traffic")["freight_demand"].mean().reset_index()
            fig = px.bar(traffic_avg, x="traffic", y="freight_demand",
                         title="Avg Demand by Traffic Level",
                         color="freight_demand", color_continuous_scale=px.colors.sequential.Blues)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)", font_color="#e2e8f0")
            st.plotly_chart(fig, width='stretch')


# -------------------- Model Performance --------------------
def page_model(metrics):
    st.markdown('<div class="section-header">🧠 Model Performance</div>', unsafe_allow_html=True)

    st.markdown("""
    ### Random Forest Regression
    Random Forest is an ensemble learning method that builds multiple decision trees
    and merges their predictions. It handles non-linear relationships well and is
    robust against overfitting — ideal for freight demand forecasting with mixed
    numerical and categorical features.
    """)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{metrics['mae']:.3f}")
    c2.metric("MSE", f"{metrics['mse']:.3f}")
    c3.metric("RMSE", f"{metrics.get('rmse', np.sqrt(metrics['mse'])):.3f}")
    c4.metric("R² Score", f"{metrics['r2']:.4f}")

    st.markdown(f"**Training samples:** {metrics['n_train']} &nbsp;&nbsp;|&nbsp;&nbsp; **Test samples:** {metrics['n_test']}")

    # Actual vs Predicted
    pred_path = Path("models/test_predictions.csv")
    if pred_path.exists():
        results = pd.read_csv(pred_path)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=results["actual"], y=results["predicted"],
            mode="markers", name="Predictions",
            marker=dict(color="#00d4ff", size=7, opacity=0.6)
        ))
        # Perfect prediction line
        min_val = min(results["actual"].min(), results["predicted"].min())
        max_val = max(results["actual"].max(), results["predicted"].max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val], y=[min_val, max_val],
            mode="lines", name="Ideal",
            line=dict(color="#f97316", dash="dash", width=2)
        ))
        fig.update_layout(
            title="Actual vs Predicted Freight Demand",
            xaxis_title="Actual Demand",
            yaxis_title="Predicted Demand",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.5)",
            font_color="#e2e8f0"
        )
        st.plotly_chart(fig, width='stretch')


# -------------------- AI Assistant --------------------
def page_ai():
    st.markdown('<div class="section-header">🤖 CARGOMIND AI – Logistics Assistant</div>', unsafe_allow_html=True)
    st.write("Ask questions about logistics, freight forecasting, or your last prediction.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Show last prediction context if available
    if "last_prediction" in st.session_state:
        p = st.session_state["last_prediction"]
        st.success(
            f"Last prediction context loaded: {p['origin']} → {p['destination']} | "
            f"Demand: **{p['prediction']}**"
        )

    # Chat display
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask CARGOMIND AI anything about logistics...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        context = ""
        if "last_prediction" in st.session_state:
            p = st.session_state["last_prediction"]
            context = (
                f"Last user prediction: {p['origin']} to {p['destination']}, "
                f"distance={p['distance']}km, weight={p['weight']}t, "
                f"fuel={p['fuel']}, weather={p['weather']}, traffic={p['traffic']}, "
                f"predicted demand={p['prediction']}"
            )

        with st.spinner("Thinking..."):
            reply = get_ai_response(user_input, context)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()


# -------------------- Main --------------------
def main():
    page = render_sidebar()

    # Ensure data & model exist
    df = load_data()
    model, encoders, metrics = ensure_model_ready()

    if page == "🏠 Home Dashboard":
        page_home(df, metrics)
    elif page == "🔮 Freight Prediction":
        page_prediction()
    elif page == "📊 Dataset Explorer":
        page_dataset(df)
    elif page == "📈 Analytics":
        page_analytics(df)
    elif page == "🧠 Model Performance":
        page_model(metrics)
    elif page == "🤖 CARGOMIND AI":
        page_ai()


if __name__ == "__main__":
    main()
