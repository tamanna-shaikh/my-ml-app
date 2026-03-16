
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="PromptML Deployed App",
    page_icon="🤖",
    layout="centered"
)

# ── Branding header ───────────────────────────────────────────
st.markdown("""
<div style='background:linear-gradient(135deg,#1a1a2e,#16213e);
            padding:1.4rem 2rem;border-radius:12px;margin-bottom:1.5rem;
            border:1px solid #0f3460;'>
  <h2 style='color:#e94560;margin:0;font-size:1.5rem;'>🤖 PromptML Studio</h2>
  <p style='color:#a0a0b0;margin:4px 0 0;font-size:0.88rem;'>
      Automated ML · Model: <strong style='color:#fff;'>AdaBoost</strong> ·
      Accuracy: <strong style='color:#4ade80;'>90%</strong> ·
      Task: <strong style='color:#fff;'>Classification</strong>
  </p>
</div>
""", unsafe_allow_html=True)

# ── Load model (silent — no error shown to user) ──────────────
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# ── Feature config from training ──────────────────────────────
features    = ['age', 'annual_income', 'coapplicant_income', 'employment_years', 'months_at_job', 'employment_type', 'education_code', 'marital_code', 'num_dependents', 'credit_score', 'loan_amount', 'loan_term_years', 'property_value', 'property_type', 'down_payment_pct', 'existing_debt', 'has_coapplicant', 'bankruptcies', 'delinquencies', 'credit_util_pct', 'num_open_loans', 'num_credit_cards', 'savings_balance', 'prev_loan_status', 'noise1', 'noise2']
task_type   = "classification"
cat_options = {}

# ── Input form ────────────────────────────────────────────────
st.subheader("📋 Enter Applicant Details")

def user_inputs():
    data = {}
    cols = st.columns(3)
    for i, col in enumerate(features):
        with cols[i % 3]:
            label = col.replace("_", " ")
            if col in cat_options:
                # Categorical → dropdown
                data[col] = st.selectbox(label, options=cat_options[col])
            else:
                # Numeric → number input with smart defaults
                if "score" in col.lower():
                    data[col] = st.number_input(label, value=650, step=1, format="%d")
                elif "income" in col.lower() or "amount" in col.lower() or "debt" in col.lower():
                    data[col] = st.number_input(label, value=500000, step=1000, format="%d")
                elif "rate" in col.lower() or "ratio" in col.lower():
                    data[col] = st.number_input(label, value=8.5, step=0.1, format="%.2f")
                elif "age" in col.lower() or "year" in col.lower() or "month" in col.lower() or "loan" in col.lower():
                    data[col] = st.number_input(label, value=5, step=1, format="%d")
                else:
                    data[col] = st.number_input(label, value=0, step=1, format="%d")
    return pd.DataFrame([data])

df = user_inputs()

st.markdown("---")

# ── Predict button ────────────────────────────────────────────
if st.button("🔮 Predict", use_container_width=True, type="primary"):
    with st.spinner("Running model..."):
        try:
            if task_type == "classification":
                from pycaret.classification import predict_model
                preds  = predict_model(model, data=df)
                result = preds["prediction_label"].iloc[0]
                score  = preds.get("prediction_score", pd.Series([None])).iloc[0]
            else:
                from pycaret.regression import predict_model
                preds  = predict_model(model, data=df)
                col    = "prediction_label" if "prediction_label" in preds.columns else "Label"
                result = round(float(preds[col].iloc[0]), 4)
                score  = None
        except Exception:
            try:
                result = model.predict(df)[0]
                score  = None
            except Exception:
                result = "Unable to predict"
                score  = None

    # ── Show result ───────────────────────────────────────────
    if task_type == "classification":
        approved = str(result) in ["1", "1.0", "True", "Approved", "Yes"]
        if approved:
            st.markdown("""
            <div style='background:#052e16;border:2px solid #4ade80;border-radius:12px;
                        padding:1.4rem 2rem;text-align:center;'>
              <h2 style='color:#4ade80;margin:0;'>✅ Approved</h2>
              <p style='color:#86efac;margin:6px 0 0;'>Application meets all criteria</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='background:#2d0a0a;border:2px solid #f87171;border-radius:12px;
                        padding:1.4rem 2rem;text-align:center;'>
              <h2 style='color:#f87171;margin:0;'>❌ Rejected</h2>
              <p style='color:#fca5a5;margin:6px 0 0;'>Application does not meet criteria</p>
            </div>""", unsafe_allow_html=True)

        if score is not None:
            st.markdown(f"""
            <p style='text-align:center;color:#888;font-size:0.85rem;margin-top:10px;'>
                Model confidence: <strong style='color:#fff;'>{float(score):.1%}</strong>
            </p>""", unsafe_allow_html=True)
    else:
        st.success(f"📊 Predicted Value: **{result}**")

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style='text-align:center;color:#555;font-size:0.75rem;'>
    ⚡ Powered by <strong>PromptML Studio</strong> ··

</p>
""", unsafe_allow_html=True)
