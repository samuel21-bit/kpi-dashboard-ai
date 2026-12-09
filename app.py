# =============================================================================
# Store KPI Dashboard with AI Assistant (Task 2)
# Shows yesterday's KPIs, two charts and a chat in which an AI (Google Gemini)
# answers questions about the revenue data.
# =============================================================================

import streamlit as st          # Streamlit turns this Python script into a web app
import pandas as pd             # pandas works with tables of data ("DataFrames")
from google import genai        # Google's official library for the Gemini AI models

# Browser tab title; "wide" uses the full screen width (good for dashboards)
st.set_page_config(page_title="KPI Dashboard", layout="wide")
st.title("Store KPI Dashboard AI")


# -----------------------------------------------------------------------------
# Load the data
# -----------------------------------------------------------------------------
# Streamlit re-runs the WHOLE script on every click. @st.cache_data makes it
# read the CSV only once and keep the result in memory, so the app stays fast.
@st.cache_data
def load_data():
    # parse_dates turns the "date" column from text into real dates,
    # so we can compare dates and calculate time periods later
    df = pd.read_csv("data.csv", parse_dates=["date"])
    return df

df = load_data()   # df = the complete table with all orders


# -----------------------------------------------------------------------------
# Filter: region selectbox
# -----------------------------------------------------------------------------
# All distinct regions, sorted alphabetically, with "All" as the first option
regions = ["All"] + sorted(df["region"].unique())
selected_region = st.selectbox("Region", regions)   # dropdown; returns the choice

# "filtered" is used for the KPIs and charts below, so the dropdown
# updates everything on the dashboard
if selected_region == "All":
    filtered = df                                         # all rows
else:
    filtered = df[df["region"] == selected_region]        # only matching rows


# -----------------------------------------------------------------------------
# KPIs for yesterday
# -----------------------------------------------------------------------------
# "Yesterday" = the latest date in the data. We use df (not filtered), so the
# date stays the same even if one region had no orders on the last day.
yesterday = df["date"].max()
df_yesterday = filtered[filtered["date"] == yesterday]    # only yesterday's orders

total_revenue = df_yesterday["revenue"].sum()             # add up all revenue
num_orders = df_yesterday["order_id"].nunique()           # count distinct orders
# Average order value = revenue / orders; "else 0" prevents division by zero
avg_order_value = total_revenue / num_orders if num_orders > 0 else 0

st.subheader(f"Yesterday ({yesterday:%d.%m.%Y})")         # e.g. "Yesterday (08.12.2026)"
col1, col2, col3 = st.columns(3)                          # three columns side by side
# .metric shows a big number with a label; ",.2f" = thousands separator, 2 decimals
col1.metric("Total revenue", f"€{total_revenue:,.2f}")
col2.metric("Orders", num_orders)
col3.metric("Average order value", f"€{avg_order_value:,.2f}")


# -----------------------------------------------------------------------------
# Data for the last 30 days (used by both charts)
# -----------------------------------------------------------------------------
# Yesterday minus 29 days = start date; counting both ends gives 30 days
start_date = yesterday - pd.Timedelta(days=29)
last_30 = filtered[filtered["date"] >= start_date]        # still respects the region filter


# -----------------------------------------------------------------------------
# Line chart: daily revenue
# -----------------------------------------------------------------------------
# Group all orders by day and add up the revenue -> one number per day
daily_revenue = last_30.groupby("date")["revenue"].sum()
# List of all 30 calendar days
all_days = pd.date_range(start_date, yesterday)
# Make sure every day appears; days without orders get 0 instead of being skipped
daily_revenue = daily_revenue.reindex(all_days, fill_value=0)

st.subheader("Daily revenue (last 30 days)")
st.line_chart(daily_revenue)                              # x-axis: date, y-axis: revenue


# -----------------------------------------------------------------------------
# Bar chart: revenue by category
# -----------------------------------------------------------------------------
# Group by category and add up the revenue -> one bar per category
category_revenue = last_30.groupby("category")["revenue"].sum()

st.subheader("Revenue by category (last 30 days)")
st.bar_chart(category_revenue)


# =============================================================================
# AI Assistant
# =============================================================================
st.subheader("AI Assistant")

# Connect to Gemini. The API key is NOT written in the code: it is read from
# Streamlit's "Secrets" (app settings on Streamlit Cloud), so it never ends up
# on GitHub. (-> Task 3)
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


# -----------------------------------------------------------------------------
# 1. Prepare the data for the AI
# -----------------------------------------------------------------------------
# The AI does not read the CSV itself. pandas calculates the numbers (exact),
# and the AI receives them as text. AI models make mistakes when adding up
# hundreds of numbers, pandas does not.

# Builds a short text block for one time period:
# total revenue, number of orders, revenue per category and per region
def summarize(data, label):
    total = data["revenue"].sum()
    orders = data["order_id"].nunique()
    by_category = data.groupby("category")["revenue"].sum().round(2)
    by_region = data.groupby("region")["revenue"].sum().round(2)
    return (
        f"### {label}\n"
        f"Total revenue: {total:.2f} EUR, orders: {orders}\n"
        f"By category:\n{by_category.to_string()}\n"      # .to_string() = table as plain text
        f"By region:\n{by_region.to_string()}\n\n"
    )

# Calculate "previous week" (Monday to Sunday):
# weekday() returns 0 for Monday ... 6 for Sunday
this_monday = yesterday - pd.Timedelta(days=yesterday.weekday())   # Monday of this week
prev_monday = this_monday - pd.Timedelta(days=7)                    # Monday of last week
prev_sunday = this_monday - pd.Timedelta(days=1)                    # Sunday of last week

# Dictionary: label of the period -> matching rows.
# We use df (all regions), so the AI can answer about every region,
# no matter what is selected in the dropdown.
periods = {
    f"Yesterday ({yesterday:%d.%m.%Y})":
        df[df["date"] == yesterday],
    "Last 7 days":
        df[df["date"] > yesterday - pd.Timedelta(days=7)],
    "Last 30 days":
        df[df["date"] > yesterday - pd.Timedelta(days=30)],
    f"Previous week ({prev_monday:%d.%m.}–{prev_sunday:%d.%m.%Y})":
        # & means "and": date must be on/after Monday AND on/before Sunday
        df[(df["date"] >= prev_monday) & (df["date"] <= prev_sunday)],
}

# Put all summaries together into one long text
data_context = ""
for label, data in periods.items():
    data_context += summarize(data, label)

# Day-by-day tables, so the AI can also answer about single days
last_30_all = df[df["date"] > yesterday - pd.Timedelta(days=30)]

# pivot_table: one row per day, one column per category, each cell = revenue sum.
# fill_value=0 puts 0 where a category had no sales on that day.
daily_by_category = last_30_all.pivot_table(
    index="date", columns="category", values="revenue",
    aggfunc="sum", fill_value=0
).round(2)
# Add a "Total" column: sum of each row (axis=1 = across the columns)
daily_by_category["Total"] = daily_by_category.sum(axis=1)

# Same as above, but with one column per region
daily_by_region = last_30_all.pivot_table(
    index="date", columns="region", values="revenue",
    aggfunc="sum", fill_value=0
).round(2)

# Add both tables to the text for the AI
data_context += "### Daily revenue by category (last 30 days)\n"
data_context += daily_by_category.to_string() + "\n\n"
data_context += "### Daily revenue by region (last 30 days)\n"
data_context += daily_by_region.to_string() + "\n\n"
# Tell the AI which day "yesterday" is, so it does not look for today's data
data_context += f"Note: yesterday is {yesterday:%d.%m.%Y}. There is no data for today yet.\n"

# Instructions for the AI + the data. "ONLY the data below" stops it
# from inventing numbers.
system_prompt = (
    "You are a helpful assistant for an online store manager. "
    "Answer questions about revenue using ONLY the data below. "
    "If the data does not contain the answer, say so. "
    "Answer briefly and use euros.\n\n" + data_context
)


# -----------------------------------------------------------------------------
# 2. Chat history
# -----------------------------------------------------------------------------
# Streamlit forgets all variables on every re-run. st.session_state is the only
# place that survives, so the chat history is stored there.
if "messages" not in st.session_state:
    st.session_state.messages = []          # first visit: start with an empty chat

# Show all earlier messages again (as chat bubbles with icons)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):      # "user" or "assistant"
        st.write(msg["content"])


# -----------------------------------------------------------------------------
# 3. New question
# -----------------------------------------------------------------------------
# Chat box at the bottom of the page; stays empty (None) until the user sends text
question = st.chat_input("Ask a question about the revenue data")
if question:
    # Save the question and show it immediately
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # Build the conversation for Gemini. It starts with a hidden exchange:
    # the "user" sends the instructions + data, the "model" confirms.
    # This is not shown on screen, because it is not in session_state.
    history = [
        {"role": "user", "parts": [{"text": system_prompt}]},
        {"role": "model", "parts": [{"text": "Understood. I will answer only with this data."}]},
    ]
    # Then add the real chat. Gemini calls the AI role "model" (not "assistant").
    # Sending the whole chat makes follow-up questions ("and in the South?") work.
    for msg in st.session_state.messages:
        role = "user" if msg["role"] == "user" else "model"
        history.append({"role": role, "parts": [{"text": msg["content"]}]})

    # try/except: if the AI request fails (server busy, limit reached, wrong key ...),
    # the app does not crash but shows a message with the reason instead
    try:
        response = client.models.generate_content(
            model="gemini-4-hydrogen",      # which Gemini model to use
            contents=history,               # the whole conversation
        )
        answer = response.text              # the AI's answer as plain text
    except Exception as error:
        answer = f"The AI service is not available right now. Please try again in a moment. (Details: {error})"

    # Show the answer and save it in the chat history
    with st.chat_message("assistant"):
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
