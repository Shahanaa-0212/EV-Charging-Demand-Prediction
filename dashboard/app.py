import joblib
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
from pathlib import Path
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "feature_engineered_data.csv"

st.set_page_config(
    page_title="EV Charging Demand Analytics",
    page_icon="⚡",
    layout="wide"
)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


df = load_data()
@st.cache_resource
def load_regression_model():
    model = joblib.load(
        BASE_DIR / "models" / "lightgbm_regression_model.pkl"
    )
    preprocessor = joblib.load(
        BASE_DIR / "models" / "regression_preprocessor.pkl"
    )
    return model, preprocessor


regression_model, regression_preprocessor = load_regression_model()
@st.cache_resource
def load_classification_model():
    model = joblib.load(
        BASE_DIR / "models" / "lightgbm_classification_model.pkl"
    )
    preprocessor = joblib.load(
        BASE_DIR / "models" / "classification_preprocessor.pkl"
    )
    return model, preprocessor


classification_model, classification_preprocessor = load_classification_model()

st.title("⚡ EV Charging Demand Prediction and Usage Pattern Analysis")
st.markdown("Interactive analytics and machine learning dashboard")

st.divider()

st.subheader("Overall EV Charging Usage")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Charging Sessions", f"{len(df):,}")

with col2:
    st.metric("Total Users", f"{df['UserID'].nunique():,}")

with col3:
    st.metric("Total Chargers", f"{df['ChargerID'].nunique():,}")

with col4:
    st.metric("Average Demand", f"{df['Demand'].mean():.2f}")

st.divider()

st.subheader("Interactive Filters")

col1, col2, col3 = st.columns(3)

with col1:
    selected_locations = st.multiselect(
        "Select Location",
        sorted(df["Location"].dropna().unique()),
        default=sorted(df["Location"].dropna().unique())
    )

with col2:
    selected_charger_types = st.multiselect(
        "Select Charger Type",
        sorted(df["ChargerType"].dropna().unique()),
        default=sorted(df["ChargerType"].dropna().unique())
    )

with col3:
    selected_companies = st.multiselect(
        "Select Charger Company",
        sorted(df["ChargerCompany"].dropna().unique()),
        default=sorted(df["ChargerCompany"].dropna().unique())
    )

filtered_df = df[
    df["Location"].isin(selected_locations) &
    df["ChargerType"].isin(selected_charger_types) &
    df["ChargerCompany"].isin(selected_companies)
]

st.subheader("Filtered Charging Statistics")

col1, col2 = st.columns(2)

with col1:
    st.metric("Filtered Sessions", f"{len(filtered_df):,}")

with col2:
    st.metric(
        "Filtered Average Demand",
        f"{filtered_df['Demand'].mean():.2f}"
        if not filtered_df.empty else "N/A"
    )

st.divider()

st.header("EV Charging Demand Analysis")

if filtered_df.empty:
    st.warning("No records match the selected filters.")

else:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Average Demand by Location")

        location_demand = (
            filtered_df.groupby("Location")["Demand"]
            .mean()
            .sort_values(ascending=False)
        )

        st.bar_chart(location_demand)

    with col2:
        st.subheader("Average Demand by Charger Type")

        charger_demand = (
            filtered_df.groupby("ChargerType")["Demand"]
            .mean()
        )

        st.bar_chart(charger_demand)

    st.subheader("Demand Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        filtered_df["Demand"].dropna(),
        bins=20,
        edgecolor="black"
    )

    ax.set_xlabel("Demand")
    ax.set_ylabel("Number of Charging Sessions")
    ax.set_title("Distribution of EV Charging Demand")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.header("Time-Based Charging Demand Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Average Demand by Hour")

        hourly_demand = (
            filtered_df.groupby("Hour")["Demand"]
            .mean()
            .sort_index()
        )

        st.line_chart(hourly_demand)

    with col2:
        st.subheader("Average Demand by Day of Week")

        weekday_order = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]

        weekday_demand = (
            filtered_df.groupby("DayName")["Demand"]
            .mean()
            .reindex(weekday_order)
        )

        st.bar_chart(weekday_demand)

    st.subheader("Average Demand by Time of Day")

    time_demand = (
        filtered_df.groupby("TimeOfDay")["Demand"]
        .mean()
        .reindex(["Morning", "Afternoon", "Evening", "Night"])
    )

    st.bar_chart(time_demand)



st.divider()

st.header("Regression - Charging Demand Prediction")

st.write("Enter charging session details to predict its demand.")

with st.form("regression_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        charger_company = st.selectbox(
            "Charger Company",
            sorted(df["ChargerCompany"].dropna().unique())
        )

        location = st.selectbox(
            "Location",
            sorted(df["Location"].dropna().unique())
        )

        charger_type = st.selectbox(
            "Charger Type",
            sorted(df["ChargerType"].dropna().unique())
        )

        hour = st.number_input("Hour", min_value=0, max_value=23, value=18)

    with col2:
        day = st.number_input("Day", min_value=1, max_value=31, value=15)

        month = st.number_input("Month", min_value=1, max_value=12, value=6)

        day_of_week = st.selectbox(
            "Day of Week",
            options=list(range(7)),
            format_func=lambda x: [
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday", "Sunday"
            ][x]
        )

        day_name = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ][day_of_week]

    with col3:
        is_weekend = st.selectbox(
            "Is Weekend?",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        time_of_day = st.selectbox(
            "Time of Day",
            ["Morning", "Afternoon", "Evening", "Night"]
        )

        charger_previous_sessions = st.number_input(
            "Previous Charger Sessions",
            min_value=0,
            value=10
        )

        user_previous_sessions = st.number_input(
            "Previous User Sessions",
            min_value=0,
            value=5
        )

    predict_button = st.form_submit_button("Predict Charging Demand")

if predict_button:

    input_data = pd.DataFrame([{
        "ChargerCompany": charger_company,
        "Location": location,
        "ChargerType": charger_type,
        "Hour": hour,
        "Day": day,
        "Month": month,
        "DayOfWeek": day_of_week,
        "DayName": day_name,
        "IsWeekend": is_weekend,
        "TimeOfDay": time_of_day,
        "ChargerPreviousSessions": charger_previous_sessions,
        "UserPreviousSessions": user_previous_sessions
    }])

    transformed_input = regression_preprocessor.transform(input_data)
    prediction = regression_model.predict(transformed_input)[0]

    st.success(f"Predicted Charging Demand: {prediction:.2f}")


st.divider()

st.header("Classification - High Demand Prediction")

st.write("Predict whether a charging session belongs to High Demand or Normal Demand.")

with st.form("classification_prediction_form"):

    st.subheader("Charging Session Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        class_company = st.selectbox(
            "Charger Company",
            sorted(df["ChargerCompany"].dropna().unique()),
            key="class_company"
        )

        class_location = st.selectbox(
            "Location",
            sorted(df["Location"].dropna().unique()),
            key="class_location"
        )

        class_type = st.selectbox(
            "Charger Type",
            sorted(df["ChargerType"].dropna().unique()),
            key="class_type"
        )

        class_hour = st.number_input(
            "Hour", 0, 23, 18, key="class_hour"
        )

    with col2:
        class_day = st.number_input(
            "Day", 1, 31, 15, key="class_day"
        )

        class_month = st.number_input(
            "Month", 1, 12, 6, key="class_month"
        )

        class_day_of_week = st.selectbox(
            "Day of Week",
            list(range(7)),
            format_func=lambda x: [
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday", "Sunday"
            ][x],
            key="class_day_of_week"
        )

        class_day_name = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ][class_day_of_week]

    with col3:
        class_weekend = st.selectbox(
            "Is Weekend?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
            key="class_weekend"
        )

        class_time = st.selectbox(
            "Time of Day",
            ["Morning", "Afternoon", "Evening", "Night"],
            key="class_time"
        )

        class_charger_sessions = st.number_input(
            "Previous Charger Sessions",
            min_value=0,
            value=10,
            key="class_charger_sessions"
        )

        class_user_sessions = st.number_input(
            "Previous User Sessions",
            min_value=0,
            value=5,
            key="class_user_sessions"
        )

    classify_button = st.form_submit_button("Predict Demand Category")

if classify_button:

    classification_input = pd.DataFrame([{
        "ChargerCompany": class_company,
        "Location": class_location,
        "ChargerType": class_type,
        "Hour": class_hour,
        "Day": class_day,
        "Month": class_month,
        "DayOfWeek": class_day_of_week,
        "DayName": class_day_name,
        "IsWeekend": class_weekend,
        "TimeOfDay": class_time,
        "ChargerPreviousSessions": class_charger_sessions,
        "UserPreviousSessions": class_user_sessions
    }])

    transformed_classification_input = (
        classification_preprocessor.transform(classification_input)
    )

    class_prediction = classification_model.predict(
        transformed_classification_input
    )[0]

    class_probabilities = classification_model.predict_proba(
        transformed_classification_input
    )[0]

    predicted_probability = class_probabilities[int(class_prediction)]

    if class_prediction == 1:
        st.success("Predicted Category: HIGH DEMAND")
    else:
        st.info("Predicted Category: NORMAL DEMAND")

    st.metric(
        "Prediction Confidence",
        f"{predicted_probability * 100:.2f}%"
    )


st.divider()

st.header("Time Series Demand Forecasting")

st.write(
    "Forecast future EV charging demand using Moving Average "
    "and Exponential Smoothing."
)

forecast_days = st.slider(
    "Select Forecast Horizon (Days)",
    min_value=7,
    max_value=60,
    value=30
)

daily_data = df.copy()

daily_data["ExactStart"] = pd.to_datetime(
    daily_data["ExactStart"]
)

daily_demand = (
    daily_data.set_index("ExactStart")["Demand"]
    .resample("D")
    .sum()
)

moving_average_history = list(daily_demand)

moving_average_forecast = []

for _ in range(forecast_days):
    prediction = np.mean(moving_average_history[-7:])
    moving_average_forecast.append(prediction)
    moving_average_history.append(prediction)

forecast_dates = pd.date_range(
    start=daily_demand.index[-1] + pd.Timedelta(days=1),
    periods=forecast_days,
    freq="D"
)

moving_average_forecast = pd.Series(
    moving_average_forecast,
    index=forecast_dates
)

es_model = ExponentialSmoothing(
    daily_demand,
    trend="add",
    seasonal=None,
    initialization_method="estimated"
)

es_fitted = es_model.fit()

es_forecast = es_fitted.forecast(forecast_days)

st.subheader("Future Demand Forecast")

forecast_comparison = pd.DataFrame({
    "Moving Average": moving_average_forecast,
    "Exponential Smoothing": es_forecast
})

st.line_chart(forecast_comparison)

st.subheader("Forecast Values")

st.dataframe(
    forecast_comparison.round(2),
    use_container_width=True
)

st.subheader("Historical Model Performance")

results_path = (
    BASE_DIR / "data" / "processed" /
    "time_series_model_results.csv"
)

if results_path.exists():
    time_series_results = pd.read_csv(results_path)
    st.dataframe(time_series_results, use_container_width=True)
else:
    st.warning("Time-series evaluation results file not found.")


st.divider()

st.header("Model Performance Comparison")

regression_results_path = (
    BASE_DIR / "data" / "processed" / "regression_model_results.csv"
)

classification_results_path = (
    BASE_DIR / "data" / "processed" / "classification_model_results.csv"
)

col1, col2 = st.columns(2)

if regression_results_path.exists():
    regression_results = pd.read_csv(regression_results_path)

    with col1:
        st.subheader("Regression Model Results")
        st.dataframe(
            regression_results,
            use_container_width=True,
            hide_index=True
        )

        regression_metrics = [
            metric for metric in ["MAE", "RMSE", "R2"]
            if metric in regression_results.columns
        ]

        if regression_metrics:
            selected_regression_metric = st.selectbox(
                "Select Regression Metric",
                regression_metrics,
                key="regression_metric"
            )

            regression_chart_data = regression_results[
                ["Model", selected_regression_metric]
            ].set_index("Model")

            st.bar_chart(regression_chart_data)

else:
    st.warning("Regression results file not found.")

if classification_results_path.exists():
    classification_results = pd.read_csv(classification_results_path)

    with col2:
        st.subheader("Classification Model Results")
        st.dataframe(
            classification_results,
            use_container_width=True,
            hide_index=True
        )

        classification_metrics = [
            metric for metric in [
                "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"
            ]
            if metric in classification_results.columns
        ]

        if classification_metrics:
            selected_classification_metric = st.selectbox(
                "Select Classification Metric",
                classification_metrics,
                key="classification_metric"
            )

            classification_chart_data = classification_results[
                ["Model", selected_classification_metric]
            ].set_index("Model")

            st.bar_chart(classification_chart_data)

else:
    st.warning("Classification results file not found.")

st.divider()

st.header("Model Explainability - SHAP and LIME")

st.write(
    "Understand how individual input features influence "
    "the model's predictions."
)

explanation_features = [
    "ChargerCompany",
    "Location",
    "ChargerType",
    "Hour",
    "Day",
    "Month",
    "DayOfWeek",
    "DayName",
    "IsWeekend",
    "TimeOfDay",
    "ChargerPreviousSessions",
    "UserPreviousSessions"
]

explanation_data = df[explanation_features].copy()

st.success("Explanation dataset prepared successfully.")

st.write("Available records:", len(explanation_data))

regression_explanation_data = regression_preprocessor.transform(
    explanation_data
)

classification_explanation_data = classification_preprocessor.transform(
    explanation_data
)

feature_names = regression_preprocessor.get_feature_names_out()

regression_explanation_sample = regression_explanation_data[:500]
classification_explanation_sample = classification_explanation_data[:500]

st.write(
    "Regression transformed data:",
    regression_explanation_data.shape
)

st.write(
    "Classification transformed data:",
    classification_explanation_data.shape
)

st.write("Transformed features:", len(feature_names))

st.subheader("SHAP Explanation - Regression")

if st.button("Generate Regression SHAP Explanation"):

    with st.spinner("Generating SHAP explanation..."):

        regression_explainer = shap.TreeExplainer(regression_model)

        regression_shap_values = regression_explainer.shap_values(
            regression_explanation_sample
        )

        plt.figure(figsize=(12, 7))

        shap.summary_plot(
            regression_shap_values,
            regression_explanation_sample,
            feature_names=feature_names,
            show=False,
            max_display=15
        )

        fig = plt.gcf()

        st.pyplot(fig)
        plt.close(fig)

        st.success("Regression SHAP explanation generated successfully!")
        
st.subheader("SHAP Explanation - Classification")

if st.button("Generate Classification SHAP Explanation"):

    with st.spinner("Generating classification SHAP explanation..."):

        classification_explainer = shap.TreeExplainer(
            classification_model
        )

        classification_shap_values = (
            classification_explainer.shap_values(
                classification_explanation_sample
            )
        )

        if isinstance(classification_shap_values, list):
            classification_shap_values = classification_shap_values[1]
        elif len(classification_shap_values.shape) == 3:
            classification_shap_values = classification_shap_values[:, :, 1]

        plt.figure(figsize=(12, 7))

        shap.summary_plot(
            classification_shap_values,
            classification_explanation_sample,
            feature_names=feature_names,
            show=False,
            max_display=15
        )

        fig = plt.gcf()

        st.pyplot(fig)
        plt.close(fig)

        st.success(
            "Classification SHAP explanation generated successfully!"
        )
        
st.divider()

st.header("LIME - Individual Prediction Explanation")

lime_sample_index = st.slider(
    "Select Charging Session",
    min_value=0,
    max_value=499,
    value=0,
    key="lime_sample_index"
)

lime_mode = st.selectbox(
    "Select Model",
    ["Regression", "Classification"],
    key="lime_mode"
)

if st.button("Generate LIME Explanation"):

    if lime_mode == "Regression":
        lime_training_data = regression_explanation_data[:500]
        lime_instance = regression_explanation_data[lime_sample_index]
        lime_predict_function = regression_model.predict
        lime_prediction = regression_model.predict(
            regression_explanation_data[lime_sample_index:lime_sample_index + 1]
        )[0]

        lime_explainer = LimeTabularExplainer(
            training_data=lime_training_data,
            feature_names=feature_names,
            mode="regression",
            discretize_continuous=True
        )

        lime_explanation = lime_explainer.explain_instance(
            lime_instance,
            lime_predict_function,
            num_features=10
        )

        st.metric("Predicted Charging Demand", f"{lime_prediction:.2f}")

    else:
        lime_training_data = classification_explanation_data[:500]
        lime_instance = classification_explanation_data[lime_sample_index]

        lime_explainer = LimeTabularExplainer(
            training_data=lime_training_data,
            feature_names=feature_names,
            mode="classification",
            discretize_continuous=True
        )

        lime_explanation = lime_explainer.explain_instance(
            lime_instance,
            classification_model.predict_proba,
            num_features=10
        )

        lime_prediction = classification_model.predict(
            classification_explanation_data[
                lime_sample_index:lime_sample_index + 1
            ]
        )[0]

        lime_probabilities = classification_model.predict_proba(
            classification_explanation_data[
                lime_sample_index:lime_sample_index + 1
            ]
        )[0]

        st.metric(
            "Predicted Category",
            "HIGH DEMAND" if lime_prediction == 1 else "NORMAL DEMAND"
        )

        st.metric(
            "High Demand Probability",
            f"{lime_probabilities[1] * 100:.2f}%"
        )

    lime_values = lime_explanation.as_list()

    lime_results = pd.DataFrame(
        lime_values,
        columns=["Feature Condition", "Contribution"]
    )

    st.subheader("Individual Prediction Explanation")
    st.bar_chart(
        lime_results.set_index("Feature Condition")
    )

    st.dataframe(lime_results, use_container_width=True)

    st.success("LIME explanation generated successfully!")