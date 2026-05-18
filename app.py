import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ==============================
# Load training dataset
# ==============================
train_df = pd.read_csv("tickets.csv")

# ==============================
# Train ML model
# ==============================
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X = vectorizer.fit_transform(train_df["text"])
y = train_df["category"]

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# ==============================
# Helper functions
# ==============================
def predict_ticket(text):
    vec = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    category = model.classes_[np.argmax(probs)]
    confidence = round(np.max(probs) * 100, 2)
    return category, confidence

def predict_urgency(text):
    text = text.lower()
    if any(word in text for word in ["urgent", "immediately", "crash", "down"]):
        return "High", 3
    elif any(word in text for word in ["refund", "billing", "charged", "issue"]):
        return "Medium", 2
    else:
        return "Low", 1

def route_ticket(category):
    routing_map = {
        "Technical": "Tech Support Team",
        "Billing": "Finance Team",
        "Account": "Account Support Team"
    }
    return routing_map.get(category, "General Support")

def assign_sla(urgency):
    if urgency == "High":
        return "24 hours"
    elif urgency == "Medium":
        return "48 hours"
    else:
        return "72 hours"

def escalation_policy(urgency):
    if urgency == "High":
        return "Escalate to Level-2 Support if unresolved in 24 hours"
    elif urgency == "Medium":
        return "Escalate after 48 hours"
    else:
        return "No escalation required"

def compensation_policy(urgency):
    if urgency == "High":
        return "Free service voucher"
    elif urgency == "Medium":
        return "Discount coupon"
    else:
        return "Apology email + priority next time"

# ==============================
# Streamlit UI - MAIN DASHBOARD
# ==============================
st.title("🎫 FlowDesk")
st.caption("AI-Powered Customer Support Ticket Classification & Routing Dashboard")

st.subheader("📝 Bulk Ticket Analysis")

user_input = st.text_area(
    "Enter multiple support tickets (one per line):",
    height=180,
    placeholder="My internet is not working\nBilling amount charged incorrectly\nUnable to reset my password"
)

if st.button("Analyze Tickets"):
    if user_input.strip() == "":
        st.warning("Please enter at least one ticket.")
    else:
        tickets = [t.strip() for t in user_input.split("\n") if t.strip()]
        results = []

        for ticket in tickets:
            category, confidence = predict_ticket(ticket)
            urgency, priority = predict_urgency(ticket)
            team = route_ticket(category)
            sla = assign_sla(urgency)
            escalation = escalation_policy(urgency)
            compensation = compensation_policy(urgency)

            results.append({
                "Ticket": ticket,
                "Category": category,
                "Confidence (%)": confidence,
                "Urgency": urgency,
                "SLA Time": sla,
                "Routed To": team,
                "Escalation": escalation,
                "Compensation": compensation,
                "Priority": priority
            })

        result_df = pd.DataFrame(results)
        result_df = result_df.sort_values(by="Priority", ascending=False)

        st.success("Tickets analyzed successfully!")
        st.dataframe(result_df, use_container_width=True)

# ==============================
# Chatbot Interface (ADDED FEATURE)
# ==============================
st.markdown("---")
st.subheader("💬 FlowDesk Assistant (Chat Mode)")

chat_ticket = st.text_input(
    "Describe your issue:",
    placeholder="e.g. My service is down and needs urgent help"
)

if st.button("Chat Analyze"):
    if chat_ticket.strip() == "":
        st.warning("Please enter a message.")
    else:
        category, confidence = predict_ticket(chat_ticket)
        urgency, _ = predict_urgency(chat_ticket)
        team = route_ticket(category)
        sla = assign_sla(urgency)
        escalation = escalation_policy(urgency)
        compensation = compensation_policy(urgency)

        st.info("🔍 Ticket Analysis Result")
        st.write("**Category:**", category)
        st.write("**Confidence:**", f"{confidence}%")
        st.write("**Urgency:**", urgency)
        st.write("**SLA Time:**", sla)
        st.write("**Assigned Team:**", team)
        st.write("**Escalation Policy:**", escalation)
        st.write("**Compensation Policy:**", compensation)
