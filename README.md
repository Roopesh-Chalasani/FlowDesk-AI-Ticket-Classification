# FlowDesk – AI Ticket Classification System

FlowDesk is an AI-powered customer support dashboard that automates ticket classification, urgency detection, routing, SLA assignment, and escalation workflows.

## Features
- Ticket category prediction using Machine Learning
- TF-IDF Vectorization + Logistic Regression
- Urgency detection and prioritization
- SLA assignment and escalation policy simulation
- Team routing automation
- Chatbot-style ticket analysis
- Streamlit interactive dashboard

## Tech Stack
- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Machine Learning

## Project Structure
- `app.py` → Main Streamlit application
- `tickets.csv` → Training dataset
- `ticket_classification_core.ipynb` → ML model experimentation notebook

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Author
Roopesh Chalasani
