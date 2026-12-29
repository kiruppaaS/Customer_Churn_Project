import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from modules.upload import read_uploaded_dataset
from modules.preprocessing import clean_dataframe
from modules.analysis import get_churn_summary, normalize_target
from modules.training import train_models
from modules.prediction import predict_probabilities
from modules.risk_analysis import add_risk_labels, risk_category
from modules.explainability import explain_customer
from modules.recommendation import generate_recommendations
from reports.customer_report import dataframe_to_csv_bytes, customer_summary_text

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Intelligence")
st.caption("Existing customer analysis • New customer prediction • Explainable AI • Retention recommendations")

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Choose page", [
        "Dataset Analysis", "Existing Customer Risk",
        "New Customer Prediction", "Model Evaluation"
    ])
    st.divider()
    st.caption("Upload a labelled dataset to train or evaluate the model.")

uploaded = st.file_uploader("Upload customer dataset (CSV or Excel)", type=["csv", "xlsx", "xls"])
if uploaded is not None:
    try:
        df = clean_dataframe(read_uploaded_dataset(uploaded))
        st.session_state["uploaded_df"] = df
        st.success(f"Dataset loaded: {len(df):,} rows × {len(df.columns)} columns")
    except Exception as e:
        st.error(f"Could not read dataset: {e}")

df = st.session_state.get("uploaded_df")

if df is None:
    st.info("Upload a labelled dataset to begin. The target column must identify churn (1) and non-churn (0).")
    st.markdown("""
    **Expected target format:** `Exited` or `Churn` with values such as 1/0, Yes/No, or Churn/Retained.

    **Important:** A historical labelled dataset is required for supervised model training.
    """)
    st.stop()

st.subheader("Dataset preview")
st.dataframe(df.head(10), use_container_width=True)

possible_targets = [c for c in df.columns if c.lower() in
                    {"exited", "churn", "churned", "churn_status", "attrition", "target"}]
default_target = possible_targets[0] if possible_targets else df.columns[-1]
target_col = st.selectbox("Select churn target column", df.columns.tolist(),
                          index=df.columns.get_loc(default_target))

normalized = normalize_target(df[target_col])
valid_mask = normalized.notna()
labelled_df = df.loc[valid_mask].copy()
labelled_df[target_col] = normalized.loc[valid_mask].astype(int)

if labelled_df.empty or labelled_df[target_col].nunique() != 2:
    st.error("Target column must contain both churn and non-churn labels. Map churn to 1 and non-churn to 0.")
    st.stop()

if st.button("Train / Refresh Models", type="primary"):
    with st.spinner("Training Random Forest and XGBoost models..."):
        try:
            metrics, X, y, X_test, y_test, rf, xgb, preprocessor = train_models(labelled_df, target_col, MODEL_DIR)
            st.session_state["metrics"] = metrics
            st.success("Models trained and saved successfully.")
        except Exception as e:
            st.error(f"Training failed: {e}")

def load_models():
    required = ["random_forest.pkl", "xgboost.pkl", "preprocessing.pkl"]
    if not all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in required):
        return None
    return (
        joblib.load(os.path.join(MODEL_DIR, required[0])),
        joblib.load(os.path.join(MODEL_DIR, required[1])),
        joblib.load(os.path.join(MODEL_DIR, required[2]))
    )

loaded = load_models()
if loaded:
    rf, xgb, artifacts = loaded
else:
    rf = xgb = artifacts = None

if page == "Dataset Analysis":
    st.header("Existing churn and non-churn analysis")
    summary = get_churn_summary(labelled_df, target_col)
    a,b,c,d = st.columns(4)
    a.metric("Total labelled customers", f"{summary['total']:,}")
    b.metric("Churn customers", f"{summary['churn']:,}")
    c.metric("Non-churn customers", f"{summary['non_churn']:,}")
    d.metric("Churn percentage", f"{summary['churn_pct']:.2f}%")
    chart_df = pd.DataFrame({
        "Customer status": ["Churn", "Non-churn"],
        "Customers": [summary["churn"], summary["non_churn"]]
    })
    st.plotly_chart(px.pie(chart_df, names="Customer status", values="Customers",
                           title="Churn vs Non-churn distribution"), use_container_width=True)
    st.subheader("Data quality")
    quality = pd.DataFrame({
        "Column": df.columns,
        "Missing values": [int(df[c].isna().sum()) for c in df.columns],
        "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns]
    })
    st.dataframe(quality, use_container_width=True)
    if summary["missing_target"]:
        st.warning(f"{summary['missing_target']} rows have missing/unrecognized target values and are excluded from labelled analysis.")

elif page == "Existing Customer Risk":
    st.header("Existing customer risk prediction")
    if rf is None:
        st.warning("Train the models first using the button above.")
    else:
        feature_cols = artifacts["feature_columns"]
        # Existing risk should focus on currently retained customers; historical churners are already churned.
        active_df = labelled_df[labelled_df[target_col] == 0].copy()
        X_active = active_df.drop(columns=[target_col])
        X_active = X_active.drop(columns=artifacts.get("id_columns", []), errors="ignore")
        # Align uploaded data to the model's exact training columns.
        X_active = X_active.reindex(columns=feature_cols)
        _, _, probs = predict_probabilities(X_active, rf, xgb, artifacts["preprocessor"])
        results = add_risk_labels(active_df, probs)
        st.caption("Risk scores are model estimates for customers labelled non-churn in the uploaded historical dataset.")
        high = int((results["Risk_Level"] == "High").sum())
        medium = int((results["Risk_Level"] == "Medium").sum())
        low = int((results["Risk_Level"] == "Low").sum())
        a,b,c = st.columns(3)
        a.metric("High risk", high)
        b.metric("Medium risk", medium)
        c.metric("Low risk", low)
        st.dataframe(results.sort_values("Churn_Probability", ascending=False), use_container_width=True)
        st.download_button("Download risk analysis CSV",
                           dataframe_to_csv_bytes(results),
                           file_name="customer_risk_analysis.csv", mime="text/csv")
        selected = st.selectbox("Select customer row for explanation",
                                results.index.tolist(), format_func=lambda i: str(results.loc[i].get("CustomerId", results.loc[i].get("Customer_ID", i))))
        row = X_active.loc[[selected]]
        explanation, method = explain_customer(row, artifacts["preprocessor"], rf)
        st.subheader(f"Explanation ({method})")
        if not explanation.empty:
            st.dataframe(explanation, use_container_width=True)
        recs = generate_recommendations(row)
        st.subheader("Suggested retention actions")
        for r in recs:
            st.write("• " + r)

elif page == "New Customer Prediction":
    st.header("Predict churn for a new customer")
    if rf is None:
        st.warning("Train the models first using the button above.")
    else:
        feature_cols = artifacts["feature_columns"]
        st.caption("Enter values for the same features used during model training.")
        values = {}
        with st.form("new_customer_form"):
            cols = st.columns(2)
            for i, col in enumerate(feature_cols):
                series = labelled_df[col]
                with cols[i % 2]:
                    if pd.api.types.is_numeric_dtype(series):
                        median = pd.to_numeric(series, errors="coerce").median()
                        default = float(median) if pd.notna(median) else 0.0
                        values[col] = st.number_input(col, value=default, key=f"new_{col}")
                    else:
                        options = series.dropna().astype(str).unique().tolist()
                        if not options:
                            options = [""]
                        values[col] = st.selectbox(col, options, key=f"new_{col}")
            submitted = st.form_submit_button("Predict churn probability", type="primary")
        if submitted:
            new_row = pd.DataFrame([{c: values[c] for c in feature_cols}])
            _, _, prob_arr = predict_probabilities(new_row, rf, xgb, artifacts["preprocessor"])
            prob = float(prob_arr[0])
            risk = risk_category(prob)
            st.metric("Churn probability", f"{prob:.1%}")
            st.subheader(f"Risk level: {risk}")
            st.progress(min(max(prob, 0.0), 1.0))
            st.write("Prediction:", "Likely to churn" if prob >= 0.5 else "Likely to stay")
            explanation, method = explain_customer(new_row, artifacts["preprocessor"], rf)
            st.subheader(f"Prediction explanation ({method})")
            if not explanation.empty:
                st.dataframe(explanation, use_container_width=True)
            st.subheader("Personalized recommendations")
            for rec in generate_recommendations(new_row):
                st.write("• " + rec)
            st.download_button("Download customer summary",
                customer_summary_text("New customer", prob, risk, generate_recommendations(new_row)),
                file_name="new_customer_churn_summary.txt", mime="text/plain")

elif page == "Model Evaluation":
    st.header("Model evaluation")
    metrics = st.session_state.get("metrics")
    if metrics:
        for name in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
            st.metric(name, f"{metrics[name]:.3f}" if pd.notna(metrics[name]) else "N/A")
        st.write("Confusion matrix (rows = actual 0/1, columns = predicted 0/1)")
        st.dataframe(pd.DataFrame(metrics["Confusion matrix"],
                                  index=["Actual non-churn", "Actual churn"],
                                  columns=["Predicted non-churn", "Predicted churn"]))
        st.text(metrics["Classification report"])
    else:
        st.info("Train / refresh the models to display evaluation metrics.")
