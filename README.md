# Customer Churn Project

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start the app:
   `streamlit run app.py`

## Dataset requirements
- One row per customer.
- A churn target column such as `Exited` or `Churn`.
- Churn labels must be 1/Yes/Churn and non-churn labels 0/No/Retained.
- The target must contain both classes.
- Remove direct identifiers such as CustomerID from model features; the training code excludes common ID column names.
- The uploaded dataset should contain the same feature columns for training and prediction.

## Important notes
- This is an educational starter implementation, not a production banking system.
- The model trains when the admin clicks "Train / Refresh Models".
- The two models' churn probabilities are averaged equally as a simple ensemble baseline.
- Risk thresholds (80% high, 40% medium) are starter thresholds; calibrate them using validation data and business costs.
- Existing risk analysis estimates risk among rows labelled non-churn in the historical dataset. It does not mean that historical churners are at risk of churning again.
- SHAP is attempted for explanations. If SHAP compatibility fails, Random Forest feature importance is shown as a fallback; feature importance is not a true per-customer explanation.
- Recommendations are transparent rule-based examples. Customize them for each sector and validate with domain experts.
- Protect customer data. Do not upload real bank personal data to an unsecured demo app.
