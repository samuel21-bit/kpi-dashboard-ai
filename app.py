import streamlit as st
import pandas as pd
from google import genai

st.set_page_config(page_title="KPI Dashboard", layout="wide")
st.title("Store KPI Dashboard AI")

@st.cache_data
def load_data():
    df = pd.read_csv("data.csv", parse_dates=["date"])
    return df

df = load_data()

# --- Filter ---
regions = ["All"] + sorted(df["region"].unique())
selected_region = st.selectbox("Region", regions)

if selected_region == "All":
    filtered = df
else:
    filtered = df[df["region"] == selected_region]

# --- KPIs for yesterday ---
yesterday = df["date"].max()
df_yesterday = filtered[filtered["date"] == yesterday]

total_revenue = df_yesterday["revenue"].sum()
num_orders = df_yesterday["order_id"].nunique()
avg_order_value = total_revenue / num_orders if num_orders > 0 else 0

st.subheader(f"Yesterday ({yesterday:%d.%m.%Y})")
col1, col2, col3 = st.columns(3)
col1.metric("Total revenue", f"€{total_revenue:,.2f}")
col2.metric("Orders", num_orders)
col3.metric("Average order value", f"€{avg_order_value:,.2f}")

# --- Data for the last 30 days ---
start_date = yesterday - pd.Timedelta(days=29)
last_30 = filtered[filtered["date"] >= start_date]

# --- Line chart: daily revenue ---
daily_revenue = last_30.groupby("date")["revenue"].sum()
all_days = pd.date_range(start_date, yesterday)
daily_revenue = daily_revenue.reindex(all_days, fill_value=0)

st.subheader("Daily revenue (last 30 days)")
st.line_chart(daily_revenue)

# --- Bar chart: revenue by category ---
category_revenue = last_30.groupby("category")["revenue"].sum()

st.subheader("Revenue by category (last 30 days)")
st.bar_chart(category_revenue)

# --- AI Assistant (connection test) ---
st.subheader("AI Assistant")
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

question = st.chat_input("Ask a question about the revenue data")
if question:
    response = client.models.generate_content(
        model="        model="gemini-4-hydrogen",",
        contents=question,
    )
    st.write(response.text)
