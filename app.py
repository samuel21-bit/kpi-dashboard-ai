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

# --- AI Assistant ---
st.subheader("AI Assistant")
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# 1. Prepare revenue summaries for the AI
def summarize(data, label):
    total = data["revenue"].sum()
    orders = data["order_id"].nunique()
    by_category = data.groupby("category")["revenue"].sum().round(2)
    by_region = data.groupby("region")["revenue"].sum().round(2)
    return (
        f"### {label}\n"
        f"Total revenue: {total:.2f} EUR, orders: {orders}\n"
        f"By category:\n{by_category.to_string()}\n"
        f"By region:\n{by_region.to_string()}\n\n"
    )

this_monday = yesterday - pd.Timedelta(days=yesterday.weekday())
prev_monday = this_monday - pd.Timedelta(days=7)
prev_sunday = this_monday - pd.Timedelta(days=1)

periods = {
    f"Yesterday ({yesterday:%d.%m.%Y})":
        df[df["date"] == yesterday],
    "Last 7 days":
        df[df["date"] > yesterday - pd.Timedelta(days=7)],
    "Last 30 days":
        df[df["date"] > yesterday - pd.Timedelta(days=30)],
    f"Previous week ({prev_monday:%d.%m.}–{prev_sunday:%d.%m.%Y})":
        df[(df["date"] >= prev_monday) & (df["date"] <= prev_sunday)],
}

data_context = ""
for label, data in periods.items():
    data_context += summarize(data, label)

last_30_all = df[df["date"] > yesterday - pd.Timedelta(days=30)]

daily_by_category = last_30_all.pivot_table(
    index="date", columns="category", values="revenue",
    aggfunc="sum", fill_value=0
).round(2)
daily_by_category["Total"] = daily_by_category.sum(axis=1)

daily_by_region = last_30_all.pivot_table(
    index="date", columns="region", values="revenue",
    aggfunc="sum", fill_value=0
).round(2)

data_context += "### Daily revenue by category (last 30 days)\n"
data_context += daily_by_category.to_string() + "\n\n"
data_context += "### Daily revenue by region (last 30 days)\n"
data_context += daily_by_region.to_string() + "\n\n"
data_context += f"Note: yesterday is {yesterday:%d.%m.%Y}. There is no data for today yet.\n"

system_prompt = (
    "You are a helpful assistant for an online store manager. "
    "Answer questions about revenue using ONLY the data below. "
    "If the data does not contain the answer, say so. "
    "Answer briefly and use euros.\n\n" + data_context
)

# 2. Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# 3. New question
question = st.chat_input("Ask a question about the revenue data")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    history = [
        {"role": "user", "parts": [{"text": system_prompt}]},
        {"role": "model", "parts": [{"text": "Understood. I will answer only with this data."}]},
    ]
    for msg in st.session_state.messages:
        role = "user" if msg["role"] == "user" else "model"
        history.append({"role": role, "parts": [{"text": msg["content"]}]})

    try:
        response = client.models.generate_content(
            model="gemini-4-hydrogen",
            contents=history,
        )
        answer = response.text
    except Exception as error:
        answer = f"The AI service is not available right now. Please try again in a moment. (Details: {error})"

    with st.chat_message("assistant"):
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
