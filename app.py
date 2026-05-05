import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import shap

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide"
)


@st.cache_data
def generate_churn_data(n_samples=2500, random_state=42):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=6,
        n_redundant=2,
        weights=[0.72, 0.28],
        random_state=random_state
    )

    df = pd.DataFrame(X, columns=[
        "tenure_score", "monthly_usage_score", "support_calls_score",
        "payment_delay_score", "contract_value_score", "engagement_score",
        "discount_score", "satisfaction_score"
    ])

    rng = np.random.default_rng(random_state)

    df["customer_id"] = [f"CUST-{i:05d}" for i in range(1, n_samples + 1)]
    df["gender"] = rng.choice(["Female", "Male"], size=n_samples)
    df["contract_type"] = rng.choice(["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.30, 0.15])
    df["internet_service"] = rng.choice(["Fiber optic", "DSL", "No"], size=n_samples, p=[0.48, 0.40, 0.12])
    df["payment_method"] = rng.choice(["Electronic check", "Credit card", "Bank transfer", "Mailed check"], size=n_samples)
    df["churn"] = y

    df["monthly_charges"] = np.round(70 + df["monthly_usage_score"] * 12 + rng.normal(0, 8, n_samples), 2)
    df["total_charges"] = np.round(abs(df["monthly_charges"] * (12 + df["tenure_score"] * 4 + rng.normal(0, 6, n_samples))), 2)
    df["support_tickets"] = np.clip((3 + df["support_calls_score"] * 1.5 + rng.normal(0, 1, n_samples)).round(), 0, 12).astype(int)

    return df


def get_features_and_target(df):
    target = "churn"
    drop_cols = ["customer_id", target]
    X = df.drop(columns=drop_cols)
    y = df[target]
    return X, y


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor, numeric_features, categorical_features


def get_feature_names(preprocessor, numeric_features, categorical_features):
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_names = cat_encoder.get_feature_names_out(categorical_features)
    return list(numeric_features) + list(cat_names)


@st.cache_resource
def train_models(df):
    X, y = get_features_and_target(df)
    preprocessor, numeric_features, categorical_features = build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_split=10,
            random_state=42,
            class_weight="balanced"
        )
    }

    trained = {}
    results = []

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"]
        )

        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV Precision": scores["test_precision"].mean(),
            "CV Recall": scores["test_recall"].mean(),
            "CV F1": scores["test_f1"].mean(),
            "CV ROC AUC": scores["test_roc_auc"].mean(),
            "Test Accuracy": accuracy_score(y_test, y_pred),
            "Test Precision": precision_score(y_test, y_pred),
            "Test Recall": recall_score(y_test, y_pred),
            "Test F1": f1_score(y_test, y_pred),
            "Test ROC AUC": roc_auc_score(y_test, y_prob)
        })

        trained[name] = {
            "pipeline": pipe,
            "y_pred": y_pred,
            "y_prob": y_prob
        }

    results_df = pd.DataFrame(results)

    return trained, results_df, X_train, X_test, y_train, y_test, numeric_features, categorical_features


df = generate_churn_data()
trained, results_df, X_train, X_test, y_train, y_test, numeric_features, categorical_features = train_models(df)

st.title("📉 Customer Churn Prediction Dashboard")
st.markdown(
    """
    A portfolio-level machine learning dashboard that predicts customer churn,
    compares Logistic Regression and Random Forest models, and explains model behavior using SHAP.
    """
)

st.sidebar.header("🔎 Interactive Filters")

contract_filter = st.sidebar.multiselect(
    "Contract Type",
    options=sorted(df["contract_type"].unique()),
    default=sorted(df["contract_type"].unique())
)

internet_filter = st.sidebar.multiselect(
    "Internet Service",
    options=sorted(df["internet_service"].unique()),
    default=sorted(df["internet_service"].unique())
)

payment_filter = st.sidebar.multiselect(
    "Payment Method",
    options=sorted(df["payment_method"].unique()),
    default=sorted(df["payment_method"].unique())
)

charge_range = st.sidebar.slider(
    "Monthly Charges",
    float(df["monthly_charges"].min()),
    float(df["monthly_charges"].max()),
    (float(df["monthly_charges"].min()), float(df["monthly_charges"].max()))
)

filtered_df = df[
    (df["contract_type"].isin(contract_filter)) &
    (df["internet_service"].isin(internet_filter)) &
    (df["payment_method"].isin(payment_filter)) &
    (df["monthly_charges"].between(charge_range[0], charge_range[1]))
]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers", f"{len(filtered_df):,}")
col2.metric("Churn Rate", f"{filtered_df['churn'].mean() * 100:.1f}%")
col3.metric("Avg Monthly Charges", f"${filtered_df['monthly_charges'].mean():.2f}")
col4.metric("Avg Support Tickets", f"{filtered_df['support_tickets'].mean():.1f}")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 EDA",
    "🤖 Model Comparison",
    "📈 Model Performance",
    "🧠 SHAP Explainability",
    "🎯 Predict Customer"
])

with tab1:
    st.subheader("Customer Churn Overview")

    c1, c2 = st.columns(2)

    churn_counts = filtered_df["churn"].map({0: "Not Churned", 1: "Churned"}).value_counts().reset_index()
    churn_counts.columns = ["Status", "Count"]

    fig_churn = px.pie(
        churn_counts,
        names="Status",
        values="Count",
        title="Churn Distribution",
        hole=0.45
    )
    c1.plotly_chart(fig_churn, use_container_width=True)

    fig_contract = px.histogram(
        filtered_df,
        x="contract_type",
        color=filtered_df["churn"].map({0: "Not Churned", 1: "Churned"}),
        barmode="group",
        title="Churn by Contract Type",
        labels={"color": "Churn Status"}
    )
    c2.plotly_chart(fig_contract, use_container_width=True)

    c3, c4 = st.columns(2)

    fig_charges = px.box(
        filtered_df,
        x=filtered_df["churn"].map({0: "Not Churned", 1: "Churned"}),
        y="monthly_charges",
        title="Monthly Charges vs Churn",
        labels={"x": "Churn Status", "monthly_charges": "Monthly Charges"}
    )
    c3.plotly_chart(fig_charges, use_container_width=True)

    fig_support = px.histogram(
        filtered_df,
        x="support_tickets",
        color=filtered_df["churn"].map({0: "Not Churned", 1: "Churned"}),
        barmode="group",
        title="Support Tickets vs Churn",
        labels={"color": "Churn Status"}
    )
    c4.plotly_chart(fig_support, use_container_width=True)

    st.dataframe(filtered_df.head(30), use_container_width=True)

with tab2:
    st.subheader("Cross-Validation and Test Performance")

    st.dataframe(results_df.round(3), use_container_width=True)

    metric_choice = st.selectbox(
        "Select metric for comparison",
        ["CV Accuracy", "CV Precision", "CV Recall", "CV F1", "CV ROC AUC", "Test Accuracy", "Test Precision", "Test Recall", "Test F1", "Test ROC AUC"]
    )

    fig_model = px.bar(
        results_df,
        x="Model",
        y=metric_choice,
        text=results_df[metric_choice].round(3),
        title=f"Model Comparison by {metric_choice}",
        range_y=[0, 1]
    )
    st.plotly_chart(fig_model, use_container_width=True)

    st.success(
        "Recruiter note: this project includes preprocessing, model training, cross-validation, evaluation, explainability, and deployment-ready app design."
    )

with tab3:
    st.subheader("Model Performance Deep Dive")

    selected_model = st.selectbox("Choose Model", list(trained.keys()))
    model_data = trained[selected_model]

    c1, c2 = st.columns(2)

    cm = confusion_matrix(y_test, model_data["y_pred"])
    cm_df = pd.DataFrame(cm, index=["Actual Not Churn", "Actual Churn"], columns=["Pred Not Churn", "Pred Churn"])

    fig_cm = px.imshow(
        cm_df,
        text_auto=True,
        title=f"Confusion Matrix - {selected_model}",
        aspect="auto"
    )
    c1.plotly_chart(fig_cm, use_container_width=True)

    fpr, tpr, _ = roc_curve(y_test, model_data["y_prob"])
    roc_auc = roc_auc_score(y_test, model_data["y_prob"])

    roc_df = pd.DataFrame({"False Positive Rate": fpr, "True Positive Rate": tpr})

    fig_roc = px.line(
        roc_df,
        x="False Positive Rate",
        y="True Positive Rate",
        title=f"ROC Curve - {selected_model} | AUC = {roc_auc:.3f}"
    )
    fig_roc.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(dash="dash")
    )
    c2.plotly_chart(fig_roc, use_container_width=True)

with tab4:
    st.subheader("SHAP Explainability")

    rf_pipeline = trained["Random Forest"]["pipeline"]
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    rf_model = rf_pipeline.named_steps["model"]

    X_test_transformed = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor, numeric_features, categorical_features)

    sample_size = min(300, X_test_transformed.shape[0])
    X_shap = X_test_transformed[:sample_size]

    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_shap)

    if isinstance(shap_values, list):
        shap_for_churn = shap_values[1]
    else:
        shap_for_churn = shap_values

    if len(shap_for_churn.shape) == 3:
        shap_for_churn = shap_for_churn[:, :, 1]

    mean_abs_shap = np.abs(shap_for_churn).mean(axis=0)

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean |SHAP Value|": mean_abs_shap
    }).sort_values("Mean |SHAP Value|", ascending=False).head(15)

    fig_shap = px.bar(
        shap_df,
        x="Mean |SHAP Value|",
        y="Feature",
        orientation="h",
        title="Top Features Driving Churn Prediction"
    )
    fig_shap.update_layout(yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig_shap, use_container_width=True)

    st.markdown(
        """
        **How to read this:**  
        Higher SHAP values mean the feature has stronger influence on the churn prediction.
        This helps explain *why* the model predicts churn instead of treating the model like a black box.
        """
    )

with tab5:
    st.subheader("Predict Churn for a New Customer")

    c1, c2, c3 = st.columns(3)

    tenure_score = c1.slider("Tenure Score", -3.0, 3.0, 0.0)
    monthly_usage_score = c1.slider("Monthly Usage Score", -3.0, 3.0, 0.0)
    support_calls_score = c1.slider("Support Calls Score", -3.0, 3.0, 0.0)
    payment_delay_score = c2.slider("Payment Delay Score", -3.0, 3.0, 0.0)
    contract_value_score = c2.slider("Contract Value Score", -3.0, 3.0, 0.0)
    engagement_score = c2.slider("Engagement Score", -3.0, 3.0, 0.0)
    discount_score = c3.slider("Discount Score", -3.0, 3.0, 0.0)
    satisfaction_score = c3.slider("Satisfaction Score", -3.0, 3.0, 0.0)

    gender = st.selectbox("Gender", ["Female", "Male"])
    contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    payment_method = st.selectbox("Payment Method", ["Electronic check", "Credit card", "Bank transfer", "Mailed check"])

    monthly_charges = st.slider("Monthly Charges", 20.0, 150.0, 75.0)
    total_charges = st.slider("Total Charges", 0.0, 9000.0, 2500.0)
    support_tickets = st.slider("Support Tickets", 0, 12, 3)

    input_df = pd.DataFrame([{
        "tenure_score": tenure_score,
        "monthly_usage_score": monthly_usage_score,
        "support_calls_score": support_calls_score,
        "payment_delay_score": payment_delay_score,
        "contract_value_score": contract_value_score,
        "engagement_score": engagement_score,
        "discount_score": discount_score,
        "satisfaction_score": satisfaction_score,
        "gender": gender,
        "contract_type": contract_type,
        "internet_service": internet_service,
        "payment_method": payment_method,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_tickets": support_tickets
    }])

    chosen_model = st.radio("Prediction Model", ["Logistic Regression", "Random Forest"], horizontal=True)

    if st.button("Predict Churn"):
        prediction = trained[chosen_model]["pipeline"].predict(input_df)[0]
        probability = trained[chosen_model]["pipeline"].predict_proba(input_df)[0][1]

        if prediction == 1:
            st.error(f"High churn risk: {probability * 100:.1f}%")
        else:
            st.success(f"Low churn risk: {probability * 100:.1f}%")

        st.progress(float(probability))
