import plotly.express as px
import streamlit as st

from src.analytics import (
    compute_channel_performance,
    compute_conversion_funnel,
    compute_kpis,
    compute_monthly_trend,
    load_and_clean_data,
    run_customer_segmentation,
    train_response_predictor,
)

st.set_page_config(
    page_title="Pre-Launch Marketing Analytics & ML",
    page_icon="🚀",
    layout="wide",
)

st.title("🚀 Pre-Launch Marketing Analytics & Machine Learning Dashboard")
st.caption("Pure Python (Pandas + Scikit-learn + Plotly + Streamlit) · Interactive Capstone Project")


@st.cache_data
def get_data():
    return load_and_clean_data()


df = get_data()

# --- Sidebar Interactive Sliders & Filters ---
st.sidebar.header("🎛️ Interactive Controls")

income_min, income_max = int(df["Income"].min()), int(df["Income"].max())
income_range = st.sidebar.slider(
    "Annual Income Range ($)",
    min_value=income_min,
    max_value=income_max,
    value=(income_min, income_max),
    step=2000,
)

age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
age_range = st.sidebar.slider(
    "Customer Age Range",
    min_value=age_min,
    max_value=age_max,
    value=(age_min, age_max),
)

education_options = sorted(df["Education"].dropna().unique().tolist())
selected_edu = st.sidebar.multiselect(
    "Education Level",
    options=education_options,
    default=education_options,
)

filtered_df = df[
    (df["Income"].between(income_range[0], income_range[1]))
    & (df["Age"].between(age_range[0], age_range[1]))
    & (df["Education"].isin(selected_edu))
]

if len(filtered_df) < 20:
    st.warning("Too few records match your current sliders. Please widen the range.")
    st.stop()

# --- Top KPIs ---
kpis = compute_kpis(filtered_df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Target Audience", f"{kpis['total_users']:,}")
c2.metric("Campaign Response Rate", f"{kpis['response_rate']:.2f}%")
c3.metric("Average Income", f"${kpis['avg_income']:,.0f}")
c4.metric("Total Spend", f"${kpis['total_spend']:,.0f}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Funnel & Channels",
        "🎬 Animated Growth",
        "🧩 ML Segmentation (K-Means)",
        "🤖 Response Predictor & Simulator",
    ]
)

with tab1:
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Channel Performance")
        ch_df = compute_channel_performance(filtered_df)
        fig_ch = px.bar(
            ch_df,
            x="Channel",
            y="Total_Purchases",
            color="Channel",
            text="Total_Purchases",
            title="Total Purchases by Acquisition Channel",
        )
        fig_ch.update_layout(showlegend=False)
        st.plotly_chart(fig_ch, use_container_width=True)

    with col_r:
        st.subheader("Pre-Launch Conversion Funnel")
        funnel_df = compute_conversion_funnel(filtered_df)
        fig_funnel = px.funnel(
            funnel_df,
            x="Users",
            y="Stage",
            title="Audience Drop-off Across Funnel Stages",
        )
        st.plotly_chart(fig_funnel, use_container_width=True)

with tab2:
    st.subheader("Animated Monthly Acquisition & Response Growth")
    st.write("Press **Play ▶** below to watch how cumulative users and campaign responders grow month by month.")
    monthly_df = compute_monthly_trend(filtered_df)
    fig_anim = px.scatter(
        monthly_df,
        x="Cumulative_Users",
        y="Cumulative_Accepted",
        size="Avg_Spend",
        color="New_Users",
        animation_frame="Join_Month",
        range_x=[0, monthly_df["Cumulative_Users"].max() * 1.1],
        range_y=[0, monthly_df["Cumulative_Accepted"].max() * 1.15],
        title="Cumulative Audience vs. Campaign Responders Over Time",
        labels={
            "Cumulative_Users": "Cumulative Users",
            "Cumulative_Accepted": "Cumulative Responders",
            "Join_Month": "Month",
        },
    )
    st.plotly_chart(fig_anim, use_container_width=True)

with tab3:
    st.subheader("Customer Segmentation (K-Means Clustering + PCA)")
    n_clusters = st.slider("Number of Customer Segments (k)", min_value=2, max_value=6, value=4)
    seg_df = run_customer_segmentation(filtered_df, n_clusters=n_clusters)

    fig_pca = px.scatter(
        seg_df,
        x="PCA_1",
        y="PCA_2",
        color="Segment",
        hover_data=["Income", "Total_Spend", "Total_Purchases"],
        title=f"2D PCA Projection of {n_clusters} Customer Segments",
        opacity=0.75,
    )
    st.plotly_chart(fig_pca, use_container_width=True)

    summary = (
        seg_df.groupby("Segment", as_index=False)
        .agg(
            Users=("ID", "count"),
            Avg_Income=("Income", "mean"),
            Avg_Spend=("Total_Spend", "mean"),
            Response_Rate=("Any_Campaign_Accepted", lambda s: round(100 * s.mean(), 2)),
        )
    )
    st.dataframe(summary.style.format({"Avg_Income": "${:,.0f}", "Avg_Spend": "${:,.0f}"}), use_container_width=True)

with tab4:
    st.subheader("Random Forest Campaign Response Predictor")
    n_trees = st.slider("Number of Trees (n_estimators)", min_value=20, max_value=200, value=100, step=20)
    model_res = train_response_predictor(filtered_df, n_estimators=n_trees)

    m1, m2 = st.columns(2)
    m1.metric("Test Accuracy", f"{model_res['accuracy']}%")
    m2.metric("ROC-AUC Score", f"{model_res['roc_auc']}")

    fig_imp = px.bar(
        model_res["importances"],
        x="Importance",
        y="Feature",
        orientation="h",
        title="Feature Importance for Predicting Campaign Response",
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()
    st.subheader("💸 Pre-Launch Budget & Conversion Simulator")
    budget = st.slider("Planned Pre-Launch Marketing Budget ($)", min_value=1000, max_value=50000, value=10000, step=1000)
    cpc = st.slider("Estimated Cost Per Click ($)", min_value=0.5, max_value=5.0, value=1.5, step=0.1)

    est_clicks = int(budget / cpc)
    est_conversions = int(est_clicks * (kpis["response_rate"] / 100.0))
    est_cac = round(budget / max(est_conversions, 1), 2)

    s1, s2, s3 = st.columns(3)
    s1.metric("Projected Clicks", f"{est_clicks:,}")
    s2.metric("Projected Conversions", f"{est_conversions:,}")
    s3.metric("Projected CAC", f"${est_cac:,.2f}")
