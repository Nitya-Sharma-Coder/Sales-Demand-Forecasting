
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Sales Demand Forecasting",
    page_icon="💰",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"


# =====================================
# 2. LOAD STORE DATA
# =====================================

@st.cache_data
def load_store_data():

    store_path = BASE_DIR / "store.csv"

    if not store_path.exists():
        raise FileNotFoundError("store.csv not found.")

    store_df = pd.read_csv(store_path)

    if "Store" not in store_df.columns:
        raise ValueError("Store column missing.")

    return store_df


# =====================================
# 3. LOAD MODEL
# =====================================

@st.cache_resource
def load_model_and_preprocessor():

    model = joblib.load(
        MODEL_DIR / "random_forest.pkl"
    )

    preprocessor = joblib.load(
        MODEL_DIR / "preprocessor.pkl"
    )

    return model, preprocessor


try:
    store_data = load_store_data()

except Exception as error:
    st.error(f"Could not load store data: {error}")
    st.stop()


# =====================================
# 4. SESSION STATE
# =====================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = None


# =====================================
# 5. HELPER FUNCTIONS
# =====================================

def get_state_holiday_name(value):

    holiday_names = {
        "0": "No Holiday",
        "a": "Public Holiday",
        "b": "Easter Holiday",
        "c": "Christmas"
    }

    return holiday_names.get(str(value), str(value))


def build_prediction_input(
    store_id,
    prediction_date,
    promotion,
    store_status,
    school_holiday,
    state_holiday,
    selected_store,
    preprocessor
):

    input_data = selected_store.copy()

    if input_data.get("Promo2") == 0:

        if "Promo2SinceWeek" in input_data:
            input_data["Promo2SinceWeek"] = 0

        if "Promo2SinceYear" in input_data:
            input_data["Promo2SinceYear"] = 0

        if "PromoInterval" in input_data:
            input_data["PromoInterval"] = "No Promo"

    # Six user inputs
    input_data["Store"] = store_id
    input_data["Date"] = pd.Timestamp(prediction_date)
    input_data["DayOfWeek"] = prediction_date.weekday() + 1
    input_data["Promo"] = promotion
    input_data["Open"] = store_status
    input_data["SchoolHoliday"] = school_holiday
    input_data["StateHoliday"] = state_holiday

    # Date features
    input_data["Year"] = prediction_date.year
    input_data["Month"] = prediction_date.month
    input_data["Day"] = prediction_date.day
    input_data["WeekOfYear"] = prediction_date.isocalendar().week

    input_data["IsWeekend"] = int(
        input_data["DayOfWeek"] in [6, 7]
    )

    # Missing indicators
    input_data["CompetitionDistance_Missing"] = int(
        pd.isna(input_data.get("CompetitionDistance"))
    )

    input_data["CompetitionMonth_Missing"] = int(
        pd.isna(input_data.get("CompetitionOpenSinceMonth"))
    )

    input_data["CompetitionYear_Missing"] = int(
        pd.isna(input_data.get("CompetitionOpenSinceYear"))
    )

    # Match training features
    if not hasattr(preprocessor, "feature_names_in_"):
        raise ValueError(
            "Saved preprocessor is missing feature_names_in_."
        )

    feature_columns = list(preprocessor.feature_names_in_)

    input_df = pd.DataFrame([input_data])

    for column in feature_columns:
        if column not in input_df.columns:
            input_df[column] = np.nan

    input_df = input_df[feature_columns].copy()

    categorical_cols = []

    if hasattr(preprocessor, "transformers_"):

        for name, transformer, columns in preprocessor.transformers_:

            if name == "cat":
                categorical_cols = list(columns)
                break

    for column in categorical_cols:

        input_df[column] = (
            input_df[column]
            .fillna("Unknown")
            .astype(str)
        )

    return input_df


# =====================================
# 6. PREDICTION FUNCTION
# =====================================

def make_sales_prediction(
    store_id,
    prediction_date,
    promotion,
    store_status,
    school_holiday,
    state_holiday
):

    if store_status == 0:
        return 0.0

    model, preprocessor = load_model_and_preprocessor()

    matching_store = store_data.loc[
        store_data["Store"] == store_id
    ]

    if matching_store.empty:
        raise ValueError("Store ID not found.")

    selected_store = matching_store.iloc[0].to_dict()

    input_df = build_prediction_input(
        store_id,
        prediction_date,
        promotion,
        store_status,
        school_holiday,
        state_holiday,
        selected_store,
        preprocessor
    )

    processed_data = preprocessor.transform(input_df)

    prediction = model.predict(processed_data)[0]

    return max(0.0, float(prediction))


# =====================================
# 7. MAIN PAGE HEADER
# =====================================

st.title("💰 Sales Demand Forecasting")

st.write(
    "Predict daily store sales"
    
)

st.divider()

# =====================================
# 9. SALES PREDICTION INPUTS
# =====================================

st.header("📊 Sales Prediction")

st.write("Enter store details to predict daily sales.")

col1, col2 = st.columns(2)

with col1:

    store_id = st.selectbox(
        "Select Store",
        sorted(store_data["Store"].dropna().unique())
    )

    prediction_date = st.date_input(
        "Select Date",
        value=datetime.today().date()
    )

    promotion = st.selectbox(
        "Promotion",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

with col2:

    store_status = st.selectbox(
        "Store Status",
        [1, 0],
        format_func=lambda x: "Open" if x == 1 else "Closed"
    )

    school_holiday = st.selectbox(
        "School Holiday",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    state_holiday = st.selectbox(
        "State Holiday",
        ["0", "a", "b", "c"],
        format_func=get_state_holiday_name
    )


st.divider()


# =====================================
# 10. PREDICT SALES
# =====================================

if st.button("🔮 Predict Sales", type="primary"):

    try:

        with st.spinner("Predicting sales..."):

            prediction = make_sales_prediction(
                store_id,
                prediction_date,
                promotion,
                store_status,
                school_holiday,
                state_holiday
            )

        st.session_state.latest_prediction = {
            "prediction": prediction,
            "store_id": int(store_id),
            "date": str(prediction_date),
            "day": prediction_date.strftime("%A"),
            "status": "Open" if store_status else "Closed",
            "promotion": "Yes" if promotion else "No",
            "school_holiday": "Yes" if school_holiday else "No",
            "state_holiday": get_state_holiday_name(state_holiday)
        }

        report_record = {
            "Generated At": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Store ID": int(store_id),
            "Date": str(prediction_date),
            "Day": prediction_date.strftime("%A"),
            "Store Status": "Open" if store_status else "Closed",
            "Promotion": "Yes" if promotion else "No",
            "School Holiday": "Yes" if school_holiday else "No",
            "State Holiday": get_state_holiday_name(state_holiday),
            "Predicted Daily Sales": round(float(prediction), 2)
        }

        st.session_state.prediction_history.append(report_record)

    except Exception as error:

        st.error("Prediction could not be completed.")
        st.exception(error)


# =====================================
# 11. PREDICTION RESULT
# =====================================

if st.session_state.latest_prediction is not None:

    result = st.session_state.latest_prediction

    st.divider()

    st.header("🎯 Prediction Result")

    st.success("Sales prediction completed successfully!")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Daily Sales",
            f"{result['prediction']:,.2f}"
        )

    with col2:

        st.metric(
            "Store Status",
            result["status"]
        )

    if result["status"] == "Closed":

        st.info(
            "The selected store is closed. "
            "Predicted daily sales are 0."
        )

    else:

        st.caption(
            "This is the estimated daily sales "
            "for the selected store and date."
        )

    with st.expander("View Prediction Details"):

        details = pd.DataFrame({

            "Input Feature": [
                "Store ID",
                "Date",
                "Day of Week",
                "Store Status",
                "Promotion",
                "School Holiday",
                "State Holiday"
            ],

            "Selected Value": [
                result["store_id"],
                result["date"],
                result["day"],
                result["status"],
                result["promotion"],
                result["school_holiday"],
                result["state_holiday"]
            ]
        })

        st.dataframe(
            details,
            use_container_width=True,
            hide_index=True
        )


# =====================================
# 12. PREDICTION REPORTS
# =====================================

st.divider()

st.header("📄 Prediction Reports")

st.write(
    "View and download the predictions generated during this app session."
)

history = st.session_state.prediction_history

if history:

    report_df = pd.DataFrame(history)

    total_predictions = len(report_df)

    st.subheader("Prediction History")

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = report_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Prediction Report (CSV)",
        data=csv_data,
        file_name="sales_prediction_report.csv",
        mime="text/csv",
        type="primary"
    )

    if st.button("Clear Prediction History"):

        st.session_state.prediction_history = []
        st.session_state.latest_prediction = None

        st.rerun()

else:

    st.info(
        "No prediction reports available yet. "
        "Make a prediction to generate your report."
    )




