import streamlit as st
import pickle
import pandas as pd

# -------------------- FILE PATHS --------------------
CLF_MODEL_PATH = r"D:\code\EMIPredict AI\preprocessing\best_classification_model.pkl"
REG_MODEL_PATH = r"D:\code\EMIPredict AI\preprocessing\best_regression_model.pkl"
DATA_PATH      = r"D:\code\EMIPredict AI\preprocessing\processed_dataset.csv"


# -------------------- LOAD MODELS --------------------
def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)

clf_model = load_model(CLF_MODEL_PATH)
reg_model = load_model(REG_MODEL_PATH)

df = pd.read_csv(DATA_PATH)


# -------------------- STREAMLIT UI --------------------
st.title("💰 EMI Prediction App")

tab1, tab2 = st.tabs(["📌 Classification (EMI Eligibility)", "📈 Regression (EMI Amount Prediction)"])

# ============================================================
#                      CLASSIFICATION TAB
# ============================================================
with tab1:
    st.header("📌 EMI Eligibility Prediction")

    numeric_columns = ["monthly_salary", "years_of_employment", "credit_score", "bank_balance"]
    
    selected_feature = st.selectbox("Select Input Feature", numeric_columns)

    user_value = st.number_input(f"Enter {selected_feature} value:")

    if st.button("Predict Eligibility"):
        try:
            prediction = clf_model.predict([[user_value]])
            result = "Eligible ✔" if prediction[0] == 1 else "Not Eligible ❌"
            st.success(f"Prediction: {result}")
        except Exception as e:
            st.error(f"Error: {e}")


# ============================================================
#                      REGRESSION TAB
# ============================================================
with tab2:
    st.header("📈 EMI Amount Prediction")

    regression_features = ["monthly_salary", "years_of_employment", "credit_score"]

    col1, col2, col3 = st.columns(3)

    input_values = []
    for col, feature in zip([col1, col2, col3], regression_features):
        with col:
            val = st.number_input(f"Enter {feature}:", value=0.0)
            input_values.append(val)

    if st.button("Predict EMI Amount"):
        try:
            emi_amount = reg_model.predict([input_values])[0]
            st.success(f"Predicted EMI Amount: ₹{emi_amount:.2f}")
        except Exception as e:
            st.error(f"Error: {e}")
