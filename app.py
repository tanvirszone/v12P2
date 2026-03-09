import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import pydeck as pdk
import shap
from geopy.distance import geodesic

st.set_page_config(page_title="Brooklyn Crash Risk Intelligence", layout="wide")

st.title("🚗 🗽🏙️🍎🚕 Brooklyn Crash Injury Intelligence Dashboard")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv("data/brooklyn_processed.csv")
df["CRASH DATE"] = pd.to_datetime(df["CRASH DATE"])

with open("models/trained_models.pkl","rb") as f:
    models = pickle.load(f)

stack_model = models["stack"]

# --------------------------------------------------
# BROOKLYN NEIGHBORHOODS
# --------------------------------------------------

neighborhoods = pd.DataFrame({

"name":[
"Williamsburg",
"Bushwick",
"Downtown Brooklyn",
"Park Slope",
"Flatbush",
"Coney Island"
],

"lat":[
40.7081,
40.6944,
40.6955,
40.6681,
40.6409,
40.5749
],

"lon":[
-73.9571,
-73.9213,
-73.9890,
-73.9800,
-73.9624,
-73.9850
]

})

# --------------------------------------------------
# HOSPITAL DATA
# --------------------------------------------------

hospitals = pd.DataFrame({

"name":[
"NYU Langone Hospital Brooklyn",
"Maimonides Medical Center",
"NewYork Presbyterian Brooklyn Methodist"
],

"lat":[
40.6457,
40.6397,
40.6683
],

"lon":[
-74.0203,
-73.9989,
-73.9797
]

})

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

start_date = st.sidebar.date_input(
"Start Date",
df["CRASH DATE"].min()
)

end_date = st.sidebar.date_input(
"End Date",
df["CRASH DATE"].max()
)

filtered = df[
(df["CRASH DATE"]>=pd.to_datetime(start_date)) &
(df["CRASH DATE"]<=pd.to_datetime(end_date))
]

# --------------------------------------------------
# KEY METRICS
# --------------------------------------------------

st.subheader("📊 Key Statistics")

col1,col2,col3,col4 = st.columns(4)

col1.metric("Days Observed",len(filtered))
col2.metric("Total Injuries",int(filtered["DAILY_INJURIES"].sum()))
col3.metric("Average Injuries / Day",round(filtered["DAILY_INJURIES"].mean(),2))
col4.metric("Max Injuries in a Day",int(filtered["DAILY_INJURIES"].max()))

# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1,tab2,tab3,tab4,tab5,tab6 = st.tabs([
"🗺 Risk Map",
"📈 Time Trends",
"🌡 Weather Analysis",
"📅 Seasonality",
"🤖 ML Model Insights",
"🔮 Future Prediction"
])

# ==================================================
# TAB 1 MAP
# ==================================================

with tab1:

    st.header("Brooklyn Risk Map")

    neighborhood_layer = pdk.Layer(
        "ScatterplotLayer",
        data=neighborhoods,
        get_position='[lon, lat]',
        get_color='[0,120,255]',
        get_radius=700
    )

    hospital_layer = pdk.Layer(
        "ScatterplotLayer",
        data=hospitals,
        get_position='[lon, lat]',
        get_color='[200,0,0]',
        get_radius=900
    )

    view_state = pdk.ViewState(
        latitude=40.65,
        longitude=-73.95,
        zoom=10
    )

    deck = pdk.Deck(
        layers=[neighborhood_layer,hospital_layer],
        initial_view_state=view_state,
        map_style="mapbox://styles/mapbox/light-v9"
    )

    st.pydeck_chart(deck)

    st.write("Blue markers show major Brooklyn neighborhoods. Red markers show major hospitals.")

# ==================================================
# TAB 2 TIME SERIES
# ==================================================

with tab2:

    st.header("Daily Injury Trend")

    fig = px.line(
        filtered,
        x="CRASH DATE",
        y="DAILY_INJURIES"
    )

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("7-Day Moving Average")

    filtered["rolling7"] = filtered["DAILY_INJURIES"].rolling(7).mean()

    fig2 = px.line(
        filtered,
        x="CRASH DATE",
        y=["DAILY_INJURIES","rolling7"]
    )

    st.plotly_chart(fig2,use_container_width=True)

# ==================================================
# TAB 3 WEATHER
# ==================================================

with tab3:

    st.header("Temperature vs Injuries")

    fig = px.scatter(
        filtered,
        x="DAILY_TEMP",
        y="DAILY_INJURIES",
        trendline="ols"
    )

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("Weekend vs Weekday Injuries")

    fig2 = px.box(
        filtered,
        x="is_weekend",
        y="DAILY_INJURIES"
    )

    st.plotly_chart(fig2,use_container_width=True)

# ==================================================
# TAB 4 SEASONALITY
# ==================================================

with tab4:

    st.header("Monthly Injury Risk")

    monthly = filtered.groupby("month")["DAILY_INJURIES"].mean()

    fig = px.bar(
        x=monthly.index,
        y=monthly.values,
        labels={"x":"Month","y":"Average Injuries"}
    )

    st.plotly_chart(fig)

    st.subheader("Day of Week Risk")

    dow = filtered.groupby("day_of_week")["DAILY_INJURIES"].mean()

    fig2 = px.bar(
        x=dow.index,
        y=dow.values
    )

    st.plotly_chart(fig2)

# ==================================================
# TAB 5 MODEL EXPLAINABILITY
# ==================================================

with tab5:

    st.header("Model Explainability (SHAP)")

    X = df.drop(columns=["CRASH DATE","DAILY_INJURIES"])

    explainer = shap.Explainer(stack_model.predict,X)

    shap_values = explainer(X[:200])

    fig = shap.plots.beeswarm(shap_values,show=False)

    st.pyplot(fig)

# ==================================================
# TAB 6 FUTURE PREDICTION
# ==================================================

with tab6:

    st.header("Future Injury Prediction")

    future_date = st.date_input("Select future date")

    expected_temp = st.slider(
    "Expected Temperature",
    -10,40,20
    )

    last_row = df.iloc[-1:].copy()

    new_row = last_row.copy()

    new_row["day_of_week"] = pd.to_datetime(future_date).dayofweek
    new_row["month"] = pd.to_datetime(future_date).month
    new_row["DAILY_TEMP"] = expected_temp

    new_row["dow_sin"] = np.sin(2*np.pi*new_row["day_of_week"]/7)
    new_row["dow_cos"] = np.cos(2*np.pi*new_row["day_of_week"]/7)

    new_row["month_sin"] = np.sin(2*np.pi*new_row["month"]/12)
    new_row["month_cos"] = np.cos(2*np.pi*new_row["month"]/12)

    X_future = new_row.drop(columns=["CRASH DATE","DAILY_INJURIES"])

    prediction = stack_model.predict(X_future)[0]

    st.metric("Predicted Injuries", round(prediction))