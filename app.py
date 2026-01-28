import streamlit as st
import pandas as pd
import numpy as np

# ============================
# 1) Load + Train Stacking Model
# ============================
@st.cache_resource
def load_and_train():
    dataset = pd.read_csv("train_u6lujuX_CVtuZ9i.csv")

    target = "Loan_Status"

    num_features = dataset.select_dtypes(include=['int64','float64']).columns.tolist()

    cat_features = dataset.select_dtypes(include=['object']).columns.tolist()
    cat_features.remove('Loan_ID')
    cat_features.remove('Loan_Status')

    # Missing Values
    for col in num_features:
        dataset[col].fillna(dataset[col].median(), inplace=True)

    for col in cat_features:
        dataset[col].fillna(dataset[col].mode()[0], inplace=True)

    # Encode Target
    dataset['Loan_Status'] = dataset['Loan_Status'].map({'Y':1,'N':0})

    # One-Hot Encoding
    dataset = pd.get_dummies(dataset, columns=cat_features, drop_first=True)

    # Drop ID
    dataset.drop("Loan_ID", axis=1, inplace=True)

    X = dataset.drop("Loan_Status", axis=1)
    y = dataset["Loan_Status"]

    feature_columns = X.columns.tolist()  # 🔹 Save exact feature structure

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier

    base_models = [
        LogisticRegression(max_iter=200),
        DecisionTreeClassifier(),
        RandomForestClassifier()
    ]

    # level 1 split for stacking
    X_lvl1, X_lvl2, y_lvl1, y_lvl2 = train_test_split(
        X_train, y_train, test_size=0.5, random_state=42)

    for model in base_models:
        model.fit(X_lvl1, y_lvl1)

    stack_train = np.column_stack([
        model.predict(X_lvl2) for model in base_models
    ])

    meta_model = LogisticRegression(max_iter=200)
    meta_model.fit(stack_train, y_lvl2)

    return base_models, meta_model, feature_columns

base_models, meta_model, feature_columns = load_and_train()

# ============================
# 2) Streamlit Input UI
# ============================

st.title("🎯 Smart Loan Approval System – Stacking Model")
st.write("Predict loan approval using a Stacking Ensemble Machine Learning Model")

st.sidebar.header("📥 Applicant Details")

applicant_income = st.sidebar.number_input("Applicant Income", min_value=0, value=5000)
coapplicant_income = st.sidebar.number_input("Co-Applicant Income", min_value=0, value=0)
loan_amount = st.sidebar.number_input("Loan Amount", min_value=0, value=150)
loan_term = st.sidebar.number_input("Loan Amount Term (Months)", min_value=1, value=360)

credit_history = st.sidebar.radio("Credit History", ["Yes", "No"])
credit_history_val = 1 if credit_history == "Yes" else 0

employment_status = st.sidebar.selectbox("Employment Status", ["Salaried", "Self-Employed"])
employment_val = 1 if employment_status == "Self-Employed" else 0

property_area = st.sidebar.selectbox("Property Area", ["Urban", "Semi-Urban", "Rural"])
property_map = {"Urban":2, "Semi-Urban":1, "Rural":0}
property_val = property_map[property_area]

# ============================
# 3) Build Input Feature Vector Matching Training Columns
# ============================
input_dict = {
    "ApplicantIncome": applicant_income,
    "CoapplicantIncome": coapplicant_income,
    "LoanAmount": loan_amount,
    "Loan_Amount_Term": loan_term,
    "Credit_History": credit_history_val,
    "Self_Employed_Yes": employment_val,
    "Property_Area_Semiurban": 1 if property_area=="Semi-Urban" else 0,
    "Property_Area_Urban": 1 if property_area=="Urban" else 0
}

input_df = pd.DataFrame([input_dict])

# Add missing dummy columns
for col in feature_columns:
    if col not in input_df.columns:
        input_df[col] = 0

# Reorder columns to match model
input_df = input_df[feature_columns]

# ============================
# 4) Architecture Display
# ============================

st.subheader("🧩 Stacking Model Architecture")
st.write("""
**Base Models**
- Logistic Regression
- Decision Tree
- Random Forest

**Meta Model**
- Logistic Regression
""")

# ============================
# 5) Prediction
# ============================

if st.button("🔘 Check Loan Eligibility (Stacking Model)"):

    base_model_names = ["Logistic Regression", "Decision Tree", "Random Forest"]
    
    base_preds = [m.predict(input_df)[0] for m in base_models]

    st.subheader("📊 Base Model Predictions")
    for name, pred in zip(base_model_names, base_preds):
        st.write(f"{name} → {'Approved' if pred==1 else 'Rejected'}")

    stack_test = np.column_stack(base_preds)
    final_pred = meta_model.predict(stack_test.reshape(1, -1))[0]

    st.subheader("🧠 Final Stacking Decision")
    if final_pred == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    st.subheader("💼 Business Interpretation")
    if final_pred == 1:
        st.write("The applicant is financially capable, showing low risk. Hence the loan is **approved**.")
    else:
        st.write("Applicant shows higher risk of default. Hence the loan is **rejected** for safety.")

st.caption("Built using: Stacking Ensemble + Streamlit")
