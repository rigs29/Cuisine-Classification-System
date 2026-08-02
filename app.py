# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Cuisine Prediction App (Streamlit)
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  This is the final, interactive web application of the pipeline. It loads
#  the two trained models (Random Forest - the selected BEST model - and
#  Logistic Regression), lets the user enter the details of a restaurant,
#  reproduces the EXACT training-time feature transformations, and predicts
#  the primary cuisine with confidence probabilities.
#
#  HOW TO RUN:
#       streamlit run app.py
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Add project root to sys.path so 'from src import config' works.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config


# ----------------------------------------------------------------------------
# 2. CONSTANTS & CONFIGURATION
# ----------------------------------------------------------------------------
BASE_DIR = config.PROJECT_ROOT

RAW_FILENAMES = ["Cognifyz Dataset.csv", "Dataset.csv"]
PREPROCESSED_FILENAME = config.PREPROCESSED_FILENAME
FEATURES_FILENAME = config.FEATURES_FILENAME

RF_MODEL_FILENAME = config.RF_MODEL_FILENAME
LR_MODEL_FILENAME = config.LR_MODEL_FILENAME

NUMERIC_FEATURES = [
    "Longitude",
    "Latitude",
    "Average Cost for two",
    "Price range",
    "Aggregate rating",
    "Votes",
]
LOG_COLS = ["Average Cost for two", "Votes"]
CATEGORICAL_FEATURES = [
    "City",
    "Country Code",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
]
OHE_MIN_FREQUENCY = 20
TARGET_COLS = ["Primary_Cuisine", "Cuisine_Label"]
RANDOM_STATE = 42


# ----------------------------------------------------------------------------
# 3. HELPER FUNCTIONS
# ----------------------------------------------------------------------------
def sanitize(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch == " " else "_"
                   for ch in name).strip().replace(" ", "_")


@st.cache_data(show_spinner="Loading the raw dataset...")
def load_raw_data() -> pd.DataFrame:
    """Load the original raw restaurant dataset (readable category names)."""
    for file_name in RAW_FILENAMES:
        file_path = config.RAW_DIR / file_name
        if os.path.exists(file_path):
            return pd.read_csv(file_path, encoding="utf-8-sig")
        file_path = config.PROJECT_ROOT / file_name
        if os.path.exists(file_path):
            return pd.read_csv(file_path, encoding="utf-8-sig")
    raise FileNotFoundError(
        f"No raw dataset found. Tried: {RAW_FILENAMES}"
    )


@st.cache_data(show_spinner="Loading the preprocessed dataset...")
def load_preprocessed_data() -> pd.DataFrame:
    file_path = config.PROCESSED_DIR / PREPROCESSED_FILENAME
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"'{PREPROCESSED_FILENAME}' not found. Please run preprocessing.py."
        )
    return pd.read_csv(file_path, encoding="utf-8-sig")


@st.cache_data(show_spinner="Loading the feature matrix...")
def load_features_data() -> pd.DataFrame:
    file_path = config.PROCESSED_DIR / FEATURES_FILENAME
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"'{FEATURES_FILENAME}' not found. Please run feature_engineering.py."
        )
    return pd.read_csv(file_path, encoding="utf-8-sig")


@st.cache_resource(show_spinner="Loading the trained models...")
def load_models():
    rf_path = config.MODELS_DIR / RF_MODEL_FILENAME
    lr_path = config.MODELS_DIR / LR_MODEL_FILENAME

    missing = [p for p in (rf_path, lr_path) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s): "
            + ", ".join(str(m) for m in missing)
            + " Please run the model-building modules first."
        )

    rf_model = joblib.load(rf_path)
    lr_model = joblib.load(lr_path)
    return rf_model, lr_model


def merge_readable_labels(prep_df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    raw_subset = raw_df[
        [
            "Restaurant ID",
            "City",
            "Country Code",
            "Currency",
            "Has Table booking",
            "Has Online delivery",
            "Is delivering now",
        ]
    ].copy()
    raw_subset = raw_subset.drop_duplicates(subset="Restaurant ID")

    merged = prep_df.merge(
        raw_subset,
        on="Restaurant ID",
        how="left",
        suffixes=("", "_lbl"),
    )

    lbl_columns = [
        "City_lbl",
        "Currency_lbl",
        "Has Table booking_lbl",
        "Has Online delivery_lbl",
        "Is delivering now_lbl",
    ]
    for col in lbl_columns:
        merged[col] = merged[col].fillna("Unknown")

    return merged


def build_cat_frame(merged: pd.DataFrame) -> pd.DataFrame:
    encode_map = {}
    for cat in CATEGORICAL_FEATURES:
        lbl_col = f"{cat}_lbl"
        if cat == "Country Code":
            encode_map[cat] = merged[cat]
        elif lbl_col in merged.columns:
            encode_map[cat] = merged[lbl_col]
        else:
            encode_map[cat] = merged[cat]
    return pd.DataFrame(encode_map)


def build_pipeline(prep_df: pd.DataFrame, raw_df: pd.DataFrame):
    merged = merge_readable_labels(prep_df, raw_df)
    cat_df = build_cat_frame(merged)

    encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=OHE_MIN_FREQUENCY,
        sparse_output=False,
    )
    encoder.fit(cat_df)

    numeric_frame = prep_df[NUMERIC_FEATURES].copy()
    for col in LOG_COLS:
        numeric_frame[col] = np.log1p(numeric_frame[col])
    scaler = StandardScaler()
    scaler.fit(numeric_frame)

    return encoder, scaler, merged


def build_feature_row(
    user_input: dict,
    encoder: OneHotEncoder,
    scaler: StandardScaler,
    feature_columns: list,
) -> pd.DataFrame:
    numeric_frame = pd.DataFrame(
        [user_input[col] for col in NUMERIC_FEATURES],
        index=NUMERIC_FEATURES,
    ).T

    for col in LOG_COLS:
        numeric_frame[col] = np.log1p(numeric_frame[col])

    scaled_array = scaler.transform(numeric_frame[NUMERIC_FEATURES])
    scaled_df = pd.DataFrame(
        scaled_array, columns=NUMERIC_FEATURES, index=numeric_frame.index
    )

    cat_frame = pd.DataFrame(
        {col: [user_input[col]] for col in CATEGORICAL_FEATURES}
    )
    encoded_array = encoder.transform(cat_frame)

    raw_names = encoder.get_feature_names_out(CATEGORICAL_FEATURES)
    feature_names = [sanitize(name) for name in raw_names]
    encoded_df = pd.DataFrame(encoded_array, columns=feature_names)
    encoded_df = encoded_df.astype(int)

    combined = pd.concat([scaled_df, encoded_df], axis=1)
    combined = combined.reindex(columns=feature_columns, fill_value=0)

    return combined


@st.cache_data(show_spinner="Running the pipeline self-check...")
def run_self_check(prep_df, features_df, _encoder, _scaler) -> dict:
    merged = merge_readable_labels(prep_df, load_raw_data())
    feature_columns = [c for c in features_df.columns if c not in TARGET_COLS]

    sample_size = min(200, len(prep_df))
    diffs = []

    for i in range(sample_size):
        user_input = {}
        for col in NUMERIC_FEATURES:
            user_input[col] = prep_df.iloc[i][col]
        for col in CATEGORICAL_FEATURES:
            lbl_col = f"{col}_lbl"
            if col == "Country Code":
                user_input[col] = prep_df.iloc[i][col]
            elif lbl_col in merged.columns:
                user_input[col] = merged.iloc[i][lbl_col]
            else:
                user_input[col] = prep_df.iloc[i][col]

        row = build_feature_row(user_input, _encoder, _scaler, feature_columns)
        stored = features_df.iloc[i][feature_columns].astype(float)
        diff = (row.iloc[0].astype(float) - stored).abs().max()
        diffs.append(float(diff))

    max_abs_diff = max(diffs) if diffs else float("inf")
    ok = max_abs_diff < 1e-6

    return {"sample_size": sample_size, "max_abs_diff": max_abs_diff, "ok": ok}


def get_cuisine_mapping(features_df: pd.DataFrame) -> dict:
    mapping_df = features_df[["Cuisine_Label", "Primary_Cuisine"]].drop_duplicates()
    return dict(zip(mapping_df["Cuisine_Label"], mapping_df["Primary_Cuisine"]))


# ----------------------------------------------------------------------------
# 4. STREAMLIT USER INTERFACE
# ----------------------------------------------------------------------------
def render_sidebar_inputs(raw_df: pd.DataFrame) -> dict:
    st.sidebar.header("Restaurant Details")
    st.sidebar.caption(
        "Enter the details of a restaurant and press **Predict Cuisine**."
    )

    cities = sorted(raw_df["City"].dropna().astype(str).unique().tolist())
    currencies = sorted(raw_df["Currency"].dropna().astype(str).unique().tolist())
    country_codes = sorted(raw_df["Country Code"].dropna().astype(int).unique().tolist())

    city = st.sidebar.selectbox("City", cities)
    country_code = st.sidebar.selectbox("Country Code", country_codes)
    currency = st.sidebar.selectbox("Currency", currencies)

    table_booking = st.sidebar.radio("Has Table Booking?", ["No", "Yes"], horizontal=True)
    online_delivery = st.sidebar.radio("Has Online Delivery?", ["No", "Yes"], horizontal=True)
    delivering_now = st.sidebar.radio("Is Delivering Now?", ["No", "Yes"], horizontal=True)

    longitude = st.sidebar.number_input("Longitude", value=77.191964, format="%.6f")
    latitude = st.sidebar.number_input("Latitude", value=28.570469, format="%.6f")
    cost_for_two = st.sidebar.number_input(
        "Average Cost for Two (local currency)", min_value=0, value=400, step=50
    )
    price_range = st.sidebar.slider(
        "Price Range (1 = cheapest, 4 = most expensive)",
        min_value=1, max_value=4, value=2,
    )
    aggregate_rating = st.sidebar.slider(
        "Aggregate Rating (0.0 - 5.0)", min_value=0.0, max_value=5.0, value=3.2, step=0.1
    )
    votes = st.sidebar.number_input("Number of Votes", min_value=0, value=31, step=1)

    return {
        "Longitude": float(longitude),
        "Latitude": float(latitude),
        "Average Cost for two": float(cost_for_two),
        "Price range": int(price_range),
        "Aggregate rating": float(aggregate_rating),
        "Votes": int(votes),
        "City": city,
        "Country Code": int(country_code),
        "Currency": currency,
        "Has Table booking": table_booking,
        "Has Online delivery": online_delivery,
        "Is delivering now": delivering_now,
    }


def render_predictions(feature_row, rf_model, lr_model, cuisine_mapping, show_lr):
    st.subheader("Prediction Results")

    rf_proba = rf_model.predict_proba(feature_row)[0]
    rf_classes = rf_model.classes_

    top_index = int(np.argmax(rf_proba))
    top_label = int(rf_classes[top_index])
    top_cuisine = cuisine_mapping.get(top_label, f"Label {top_label}")
    top_prob = float(rf_proba[top_index])

    st.markdown(f"### \U0001F35D Predicted Cuisine (Random Forest): **{top_cuisine}**")
    st.markdown(f"Confidence: **{top_prob:.1%}** ({top_prob:.3f})")

    order = np.argsort(rf_proba)[::-1][:5]
    top5 = []
    for idx in order:
        label = int(rf_classes[idx])
        name = cuisine_mapping.get(label, f"Label {label}")
        top5.append({"Cuisine": name, "Probability": float(rf_proba[idx])})

    top5_df = pd.DataFrame(top5)
    st.markdown("**Top 5 predicted cuisines:**")
    st.dataframe(top5_df, hide_index=True, use_container_width=True)

    chart_df = top5_df.set_index("Cuisine")[["Probability"]]
    st.bar_chart(chart_df, color="#FF6B6B")

    st.info(
        "The Random Forest model averages the votes of 200 decision trees. "
        "The cuisine with the highest probability is the model's best guess, "
        "and the bar chart shows how confident it is compared with the "
        "next-best alternatives."
    )

    if show_lr:
        st.divider()
        st.markdown("### \U0001F4CA Logistic Regression Comparison")

        lr_proba = lr_model.predict_proba(feature_row)[0]
        lr_classes = lr_model.classes_

        lr_top_index = int(np.argmax(lr_proba))
        lr_top_label = int(lr_classes[lr_top_index])
        lr_cuisine = cuisine_mapping.get(lr_top_label, f"Label {lr_top_label}")
        lr_top_prob = float(lr_proba[lr_top_index])

        st.markdown(
            f"Predicted cuisine: **{lr_cuisine}** "
            f"with confidence **{lr_top_prob:.1%}**"
        )

        col1, col2 = st.columns(2)
        col1.metric("Random Forest", top_cuisine, f"{top_prob:.1%}")
        col2.metric("Logistic Regression", lr_cuisine, f"{lr_top_prob:.1%}")

        st.info(
            "Random Forest was selected as the overall best model because it "
            "achieved a higher F1 score (weighted 0.2832 vs 0.2075) and a "
            "higher macro F1 (0.1168 vs 0.0463), meaning it handles the "
            "rare cuisines far better."
        )


# ----------------------------------------------------------------------------
# 5. MAIN FUNCTION
# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Cuisine Classifier",
        page_icon="\U0001F35D",
        layout="wide",
    )

    st.title("\U0001F35D Restaurant Cuisine Classifier")
    st.caption(
        "Cognifyz ML Internship - Task 3 | Author: Rugved Kulkarni | "
        "02 August 2026"
    )
    st.markdown(
        "This app predicts the **primary cuisine** of a restaurant using the "
        "**Random Forest** model that was selected as the best classifier "
        "during the model-comparison stage of the pipeline."
    )

    try:
        raw_df = load_raw_data()
        prep_df = load_preprocessed_data()
        features_df = load_features_data()
        rf_model, lr_model = load_models()

        encoder, scaler, _ = build_pipeline(prep_df, raw_df)
        cuisine_mapping = get_cuisine_mapping(features_df)

        feature_columns = [c for c in features_df.columns if c not in TARGET_COLS]

        with st.expander("Pipeline self-check (run once)"):
            st.markdown(
                "The app rebuilds the exact training-time encoders. This "
                "check rebuilds the first 200 rows and compares them with "
                "the stored feature matrix."
            )
            check = run_self_check(prep_df, features_df, encoder, scaler)
            if check["ok"]:
                st.success(
                    f"Self-check passed! {check['sample_size']:,} rows "
                    f"rebuilt with max absolute difference "
                    f"{check['max_abs_diff']:.2e} (< 1e-6)."
                )
            else:
                st.error(
                    f"Self-check FAILED: max absolute difference "
                    f"{check['max_abs_diff']:.2e}."
                )

        user_input = render_sidebar_inputs(raw_df)

        predict_clicked = st.sidebar.button("Predict Cuisine", type="primary")
        show_lr = st.sidebar.checkbox(
            "Show Logistic Regression comparison", value=True
        )

        st.sidebar.divider()
        st.sidebar.caption(
            "Model: Random Forest (200 trees, balanced subsample) trained "
            "on 7,633 restaurants across 119 cuisine classes."
        )

        if predict_clicked:
            feature_row = build_feature_row(
                user_input, encoder, scaler, feature_columns
            )
            render_predictions(feature_row, rf_model, lr_model, cuisine_mapping, show_lr)
        else:
            st.info(
                "Fill in the restaurant details on the left, then press "
                "**Predict Cuisine**."
            )

    except FileNotFoundError as file_error:
        st.error(f"Missing file: {file_error}")
    except Exception as unexpected_error:
        st.error(f"An unexpected error occurred: {unexpected_error}")
        st.stop()


if __name__ == "__main__":
    main()
