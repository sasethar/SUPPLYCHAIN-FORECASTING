import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="Advanced Forecasting", layout="wide")

# -------------------------------
# 🎨 LIGHT BLUE UI STYLE
# -------------------------------
st.markdown("""
<style>

/* Main background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(to right, #eaf4ff, #f7fbff);
    color: #0f172a;
}

/* Force readable text across the app */
[data-testid="stAppViewContainer"] *,
[data-testid="stSidebar"] * {
    color: #0f172a !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #f0f7ff;
}

/* Title */
.big-title {
    font-size: 42px;
    font-weight: 800;
    color: #1e3a8a;
    text-shadow: 1px 1px 2px rgba(15, 23, 42, 0.2);
}

.subtitle {
    font-size: 18px;
    color: #334155;
}

/* Section headers */
.stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown h5,
.stMarkdown strong, .stMarkdown p {
    color: #0f172a !important;
}

/* Cards */
.card {
    padding: 22px;
    border-radius: 16px;
    color: white;
    text-align: center;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.12);
}

.card h4, .card h2 {
    color: white !important;
}

.blue { background: linear-gradient(135deg, #3b82f6, #2563eb); }
.green { background: linear-gradient(135deg, #10b981, #059669); }
.orange { background: linear-gradient(135deg, #f59e0b, #d97706); }

/* Sidebar label emphasis */
[data-testid="stSidebar"] .css-1d391kg, [data-testid="stSidebar"] label {
    color: #0f172a !important;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# HEADER
# -------------------------------
st.markdown("<div class='big-title'>📊 Intelligent Supply Chain Forecasting System</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-driven Demand Prediction & Decision Support</div>", unsafe_allow_html=True)

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("sales_orders.csv")
    df['Order_Date'] = pd.to_datetime(df['Order_Date'], errors='coerce')
    df = df.dropna()

    product_map = {
        "PROD00135": "Smart Watch",
        "PROD00147": "Laptop",
        "PROD00172": "Headphones",
        "PROD00063": "Mobile Phone",
        "PROD00065": "Tablet"
    }

    df['Product_Name'] = df['Product_ID'].map(product_map)
    df = df[df['Product_Name'].notna()]

    return df

df = load_data()

# -------------------------------
# 🎛️ SIDEBAR
# -------------------------------
st.sidebar.markdown("## 🎛️ Control Panel")

st.sidebar.markdown("### 📦 Product Selection")
product = st.sidebar.selectbox(
    "Choose Product",
    ["All"] + list(df['Product_Name'].unique())
)

st.sidebar.markdown("### 📅 Forecast Settings")
forecast_horizon = st.sidebar.slider("Forecast Months", 6, 36, 24)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Dataset Info")
st.sidebar.write(f"✔ Total Records: {len(df)}")
st.sidebar.write(f"✔ Products: {df['Product_Name'].nunique()}")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎯 Current Selection")
st.sidebar.write(f"📦 Product: **{product}**")
st.sidebar.write(f"📅 Horizon: **{forecast_horizon} months**")

st.sidebar.markdown("---")
st.sidebar.info("Use controls to adjust forecasting and filter products.")

# -------------------------------
# FILTER DATA
# -------------------------------
filtered_df = df[df['Product_Name'] == product] if product != "All" else df.copy()

# -------------------------------
# TIME SERIES
# -------------------------------
data = filtered_df.groupby(
    pd.Grouper(key='Order_Date', freq='ME')
)['Order_Total'].sum().dropna()

# -------------------------------
# 📊 CARDS
# -------------------------------
col1, col2, col3 = st.columns(3)

col1.markdown(f"<div class='card blue'><h4>Total Sales</h4><h2>{int(data.sum())}</h2></div>", unsafe_allow_html=True)
col2.markdown(f"<div class='card green'><h4>Average Demand</h4><h2>{int(data.mean())}</h2></div>", unsafe_allow_html=True)
col3.markdown(f"<div class='card orange'><h4>Peak Demand</h4><h2>{int(data.max())}</h2></div>", unsafe_allow_html=True)

# -------------------------------
# INFO
# -------------------------------
st.subheader("🧠 Forecast Intelligence")
st.info("Future demand prediction using time-series and machine learning models.")

# -------------------------------
# ARIMA
# -------------------------------
if len(data) > 12:

    train = data[:-3]
    test = data[-3:]

    model = ARIMA(train, order=(5,1,0))
    fit = model.fit()

    pred = fit.forecast(3)
    mape = mean_absolute_percentage_error(test, pred)

    final_model = ARIMA(data, order=(5,1,0)).fit()
    forecast = final_model.get_forecast(steps=forecast_horizon)

    forecast_values = forecast.predicted_mean
    conf = forecast.conf_int()

    st.subheader("📈 Demand Forecast")

    fig, ax = plt.subplots(figsize=(12,5))
    ax.plot(data, label="Actual")
    ax.plot(forecast_values, label="Forecast", linestyle="--")

    ax.fill_between(
        forecast_values.index,
        conf.iloc[:,0],
        conf.iloc[:,1],
        alpha=0.2
    )

    ax.legend()
    st.pyplot(fig)

    st.subheader("📊 Model Performance")
    st.write(f"MAPE Error: {round(mape*100,2)}%")

else:
    st.error("Not enough data")

# -------------------------------
# ML COMPARISON
# -------------------------------
st.subheader("🤖 ML Comparison")

df_ml = data.reset_index()
df_ml['t'] = np.arange(len(df_ml))

lr = LinearRegression()
lr.fit(df_ml[['t']], df_ml['Order_Total'])

future_t = np.arange(len(df_ml), len(df_ml)+forecast_horizon).reshape(-1,1)
ml_forecast = lr.predict(future_t)

fig2, ax2 = plt.subplots(figsize=(12,5))
ax2.plot(data.values, label="Actual")
ax2.plot(range(len(data), len(data)+forecast_horizon), ml_forecast, label="ML Forecast")

ax2.legend()
st.pyplot(fig2)

# -------------------------------
# 🚨 ANOMALY
# -------------------------------
st.subheader("🚨 Anomaly Detection")

iso = IsolationForest(contamination=0.05)
anomaly = iso.fit_predict(data.values.reshape(-1,1))

fig3, ax3 = plt.subplots(figsize=(12,5))
ax3.plot(data.index, data.values)
ax3.scatter(data.index[anomaly==-1], data.values[anomaly==-1], color='red')

st.pyplot(fig3)

# -------------------------------
# 📦 CLASSIFICATION
# -------------------------------
st.subheader("📦 Demand Classification")

forecast_df = forecast_values.reset_index()
forecast_df.columns = ['Date','Sales']

forecast_df['Category'] = np.where(
    forecast_df['Sales'] > forecast_df['Sales'].mean()*1.2,
    "High Demand",
    np.where(
        forecast_df['Sales'] < forecast_df['Sales'].mean()*0.8,
        "Low Demand",
        "Normal"
    )
)

st.dataframe(forecast_df)

# -------------------------------
# 🎯 WHAT-IF
# -------------------------------
st.subheader("🎯 Scenario Simulation")

growth = st.slider("Increase Demand %", -20, 50, 10)

adjusted = forecast_df.copy()
adjusted['Adjusted_Sales'] = adjusted['Sales'] * (1 + growth/100)

st.line_chart(adjusted.set_index('Date')[['Sales','Adjusted_Sales']])

# -------------------------------
# SUMMARY
# -------------------------------
st.subheader("📋 Executive Summary")

trend = "increasing" if forecast_df['Sales'].iloc[-1] > forecast_df['Sales'].iloc[0] else "decreasing"

st.write(f"""
✔ Product: {product}  
✔ Trend: {trend}  
✔ Horizon: {forecast_horizon} months  
✔ Peak Demand: {forecast_df.loc[forecast_df['Sales'].idxmax(), 'Date']}  
✔ Accuracy: {round(mape*100,2)}%  
""")

# -------------------------------
# DOWNLOAD
# -------------------------------
st.subheader("📥 Download Forecast")

st.download_button(
    "Download CSV",
    forecast_df.to_csv(index=False).encode('utf-8'),
    "forecast.csv",
    "text/csv"
)





# -------------------------------
# 🤖 SMART DEMAND PREDICTION (REALISTIC)
# -------------------------------
st.subheader("🤖 Smart Demand Prediction")

st.markdown("👉 Predict demand based on trend + business adjustments")

# -------------------------------
# BASE FORECAST VALUE
# -------------------------------
base_demand = forecast_values.iloc[0]   # next period demand (real model output)

# -------------------------------
# USER INPUT (REALISTIC RANGES)
# -------------------------------
col1, col2, col3 = st.columns(3)

price_change = col1.slider("💰 Price Change (%)", -30, 30, 0)
discount = col2.slider("🏷️ Discount Offered (%)", 0, 40, 10)
marketing_change = col3.slider("📢 Marketing Increase (%)", -20, 50, 10)

# -------------------------------
# REAL-WORLD IMPACT MODEL
# -------------------------------

# Price elasticity (real concept)
price_impact = -0.8 * (price_change / 100)

# Discount effect (boosts demand)
discount_impact = 0.6 * (discount / 100)

# Marketing effect (boosts awareness)
marketing_impact = 0.7 * (marketing_change / 100)

# Final predicted demand
predicted_value = base_demand * (1 + price_impact + discount_impact + marketing_impact)

predicted_value = max(predicted_value, 0)

# -------------------------------
# DISPLAY RESULT
# -------------------------------
st.markdown("### 📊 Predicted Demand (Next Period)")

colA, colB = st.columns(2)

colA.markdown(f"""
<div style="
padding:25px;
border-radius:12px;
background:linear-gradient(135deg,#3b82f6,#2563eb);
color:white;
text-align:center;">
<h2>Predicted Demand</h2>
<h1>{int(predicted_value)}</h1>
<p>Base Forecast: {int(base_demand)}</p>
</div>
""", unsafe_allow_html=True)

# -------------------------------
# CATEGORY LOGIC
# -------------------------------
change_ratio = predicted_value / base_demand

if change_ratio > 1.15:
    category = "High Demand"
    msg = "🚀 Increase inventory & logistics capacity"
    color = "orange"

elif change_ratio < 0.85:
    category = "Low Demand"
    msg = "⚠️ Reduce stock & avoid overproduction"
    color = "green"

else:
    category = "Stable Demand"
    msg = "✅ Maintain current operations"
    color = "blue"

colB.markdown(f"""
<div style="
padding:25px;
border-radius:12px;
border:2px solid #3b82f6;
text-align:center;">
<h3 style="color:{color}">{category}</h3>
<p>{msg}</p>
</div>
""", unsafe_allow_html=True)