from flask import Flask, render_template,send_file,request
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

app = Flask(__name__)
def run_analysis():

    df = pd.read_csv(
        "customer_churn_dataset.csv"
    )


    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]

    if y.dtype == "object":
        y = y.map({
            "Yes": 1,
            "No": 0,
            "yes": 1,
            "no": 0
        })

    categorical_features = [
        "contract",
        "payment_method",
        "internet_service",
        "tech_support",
        "online_security"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ],
        remainder="passthrough"
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = round(
        accuracy_score(y_test, predictions) * 100,
        2
    )

    auc = round(
        roc_auc_score(y_test, probabilities),
        3
    )

    all_probs = model.predict_proba(X)[:, 1]

    df["churn_probability"] = np.round(
        all_probs * 100,
        2
    )

    def risk_level(prob):
        if prob >= 70:
            return "High"
        elif prob >= 40:
            return "Medium"
        return "Low"

    df["risk_level"] = df[
        "churn_probability"
    ].apply(risk_level)

    revenue_at_risk = df[
        df["risk_level"] == "High"
    ]["monthly_charges"].sum()

    top_customers = (
        df.sort_values(
            "churn_probability",
            ascending=False
        )
        [["customer_id",
        "churn_probability",
        "risk_level"]]
        .head(10)
        .to_dict("records")
    )
    rf_model = model.named_steps["classifier"]

    feature_names = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False)

    all_customers = (
    df[
        [
            "customer_id",
            "churn_probability",
            "risk_level"
        ]
    ]
    .sort_values(
        "churn_probability",
        ascending=False
    )
    .to_dict("records"))

    return {
        "accuracy": accuracy,
        "auc": auc,
        "revenue": round(revenue_at_risk, 2),
        "customers": top_customers,
        "all_customers": all_customers,
        "importance": importance_df.head(10).to_dict("records")
    }
analysis_data = run_analysis()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/results")
def results():
    return render_template(
        "result.html",
        accuracy=analysis_data["accuracy"],
        auc=analysis_data["auc"],
        revenue=analysis_data["revenue"],
        customers=analysis_data["customers"])
from flask import request

@app.route("/customers")
def customers():

    page = request.args.get("page", 1, type=int)
    search = request.args.get("search", "").strip()
    risk = request.args.get("risk", "all").lower()

    customers = analysis_data["all_customers"]

    if search:
        customers = [
            c for c in customers
            if search.lower() in str(c["customer_id"]).lower()
        ]

    if risk != "all":
        customers = [
            c for c in customers
            if c["risk_level"].lower() == risk
        ]

    per_page = 50

    total_customers = len(customers)
    total_pages = max(
        1,
        (total_customers + per_page - 1) // per_page
    )

    start = (page - 1) * per_page
    end = start + per_page

    paginated_customers = customers[start:end]

    return render_template(
        "customers.html",
        customers=paginated_customers,
        page=page,
        total_pages=total_pages,
        search=search,
        risk=risk,
        total_customers=total_customers
    )
@app.route("/risk_chart")
def risk_chart():

    risk_counts = {}

    for c in analysis_data["all_customers"]:

        risk = c["risk_level"]

        risk_counts[risk] = (
            risk_counts.get(risk, 0) + 1
        )

    fig = px.pie(
        names=list(risk_counts.keys()),
        values=list(risk_counts.values()),
        title="Risk Distribution"
    )

    return fig.to_html(full_html=False)
@app.route("/feature_chart")
def feature_chart():
    imp = pd.DataFrame(
       analysis_data["importance"]
    )

    fig = px.bar(
        imp,
        x="importance",
        y="feature",
        orientation="h",
        title="Top Feature Importance"
    )

    fig.update_layout(
        template="plotly_dark"
    )

    return fig.to_html(
        full_html=False
    )

@app.route("/analytics")
def analytics():
    return render_template(
        "analytics.html",
        accuracy=analysis_data["accuracy"],
        auc=analysis_data["auc"],
        revenue=analysis_data["revenue"]
    )


@app.route("/reports")
def reports():
    return render_template(
        "reports.html",
        accuracy=analysis_data["accuracy"],
        auc=analysis_data["auc"],
        revenue=analysis_data["revenue"],
        customers=analysis_data["customers"]
    )
@app.route("/download/csv")
def download_csv():

    df = pd.read_csv("customer_churn_dataset.csv")

    return send_file(
        "customer_churn_dataset.csv",
        as_attachment=True
    )
if __name__ == "__main__":
    app.run(debug=True)
