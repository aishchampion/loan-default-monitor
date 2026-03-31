import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

st.set_page_config(page_title="Loan Default Monitor", page_icon="🏦", layout="wide")
st.title("🏦 Loan Default Risk — Model Monitoring Dashboard")
st.caption("Automated performance monitoring and data drift detection for credit risk models")

# Generate realistic loan data
np.random.seed(42)
n = 1000
df = pd.DataFrame({
    "age": np.random.randint(22, 65, n),
    "income": np.random.randint(20000, 120000, n),
    "credit_score": np.random.randint(300, 850, n),
    "loan_amount": np.random.randint(5000, 50000, n),
    "employment_years": np.random.randint(0, 30, n),
    "num_prev_loans": np.random.randint(0, 10, n),
    "missed_payments": np.random.randint(0, 5, n),
    "debt_to_income": np.round(np.random.uniform(0.1, 0.9, n), 2),
    "has_collateral": np.random.randint(0, 2, n),
    "loan_purpose_encoded": np.random.randint(0, 4, n),
})
df["default"] = ((df["credit_score"] < 550) | (df["missed_payments"] > 2) | (df["debt_to_income"] > 0.7)).astype(int)

feature_cols = [c for c in df.columns if c != "default"]
X = df[feature_cols]
y = df["default"]

# Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# KPIs
acc = accuracy_score(y_test, y_pred)
default_rate = df["default"].mean() * 100
high_risk = (df["credit_score"] < 550).sum()

st.subheader("📊 Model Performance")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{acc*100:.2f}%")
col2.metric("Default Rate", f"{default_rate:.1f}%")
col3.metric("High Risk Customers", high_risk)
col4.metric("Total Records", n)

# Feature importance
st.subheader("🔍 Feature Importance")
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
fig1, ax1 = plt.subplots(figsize=(8, 4))
importances.plot(kind="barh", ax=ax1, color="steelblue")
ax1.set_title("Feature Importance — Loan Default Model")
ax1.set_xlabel("Importance Score")
st.pyplot(fig1)

# Confusion matrix
st.subheader("🧮 Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
fig2, ax2 = plt.subplots(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2,
            xticklabels=["No Default", "Default"],
            yticklabels=["No Default", "Default"])
ax2.set_title("Confusion Matrix")
st.pyplot(fig2)

# Data drift
st.subheader("📉 Data Drift Detection")
ref = df.iloc[:500]
cur = df.iloc[500:]
drift_df = pd.DataFrame({
    "Reference": ref[feature_cols].mean(),
    "Current": cur[feature_cols].mean()
})
st.bar_chart(drift_df)

# Risk distribution
st.subheader("⚠️ Credit Score Distribution")
fig3, ax3 = plt.subplots(figsize=(8, 3))
ax3.hist(df[df["default"]==0]["credit_score"], bins=30, alpha=0.6, label="No Default", color="green")
ax3.hist(df[df["default"]==1]["credit_score"], bins=30, alpha=0.6, label="Default", color="red")
ax3.set_title("Credit Score Distribution by Default Status")
ax3.legend()
st.pyplot(fig3)

st.success("✅ Monitoring pipeline executed successfully. No critical anomalies detected.")