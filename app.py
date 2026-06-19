import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from supabase import create_client

from shap_explain import build_explanation, confidence_text, get_shap_values
from similar_trials import get_labeled_historical_trials, find_similar_trials


ONGOING_STATUSES = [
    "RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "NOT_YET_RECRUITING",
]

TRIAL_FIELDS = [
    "nct_id",
    "title",
    "intervention_names",
    "status",
    "phase",
    "enrollment",
    "sponsor",
    "primary_outcome",
    "endpoint_intent",
    "population_segment",
    "comparator_type",
    "primary_completion_date",
]


@st.cache_resource
def get_supabase_client():
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        return None

    return create_client(url, key)


@st.cache_data(ttl=300)
def get_ongoing_trials():
    supabase = get_supabase_client()

    if supabase is None:
        return []

    response = (
        supabase
        .table("ra_v1_trials")
        .select("*")
        .in_("status", ONGOING_STATUSES)
        .execute()
    )

    return response.data or []


@st.cache_data(ttl=300)
def get_historical_trials():
    return get_labeled_historical_trials()


def trial_label(trial):
    nct_id = trial.get("nct_id") or "Unknown NCT"
    title = trial.get("title") or "Untitled trial"
    return f"{nct_id} - {title}"


def show_trial_information(trial):
    st.subheader("Trial Information")

    trial_info = {
        field: trial.get(field)
        for field in TRIAL_FIELDS
    }

    st.dataframe(
        pd.DataFrame([trial_info]),
        use_container_width=True,
        hide_index=True,
    )


def show_drivers(title, drivers, message_fn, empty_message):
    st.subheader(title)

    if not drivers:
        st.info(empty_message)
        return

    for driver in drivers:
        message_fn(driver)


def main():
    st.set_page_config(page_title="RA Trial POS", layout="wide")
    st.title("RA Trial POS Dashboard")

    if get_supabase_client() is None:
        st.error("Supabase credentials were not found in the .env file.")
        return

    ongoing_trials = get_ongoing_trials()

    if not ongoing_trials:
        st.warning("No ongoing RA trials found.")
        return

    selected_label = st.selectbox(
        "Select an ongoing RA trial",
        options=[trial_label(trial) for trial in ongoing_trials],
    )

    selected_index = [trial_label(trial) for trial in ongoing_trials].index(selected_label)
    selected_trial = ongoing_trials[selected_index]

    show_trial_information(selected_trial)

    try:
        pos, shap_df = get_shap_values(selected_trial)
        historical_trials = get_historical_trials()
        positive_drivers, negative_drivers = build_explanation(
            selected_trial,
            shap_df,
            historical_trials,
        )
        similar_trials = find_similar_trials(
            selected_trial,
            historical_trials,
            top_n=5,
        )
    except Exception as exc:
        st.error(f"Could not generate POS analysis: {exc}")
        return

    st.subheader("Model Prediction")
    st.metric("POS Score", f"{pos:.1%}")
    st.write(f"Confidence: {confidence_text(pos)}")

    show_drivers(
        "Positive Drivers",
        positive_drivers,
        st.success,
        "No positive drivers found among phase, enrollment, endpoint, population, or comparator.",
    )

    show_drivers(
        "Negative Drivers",
        negative_drivers,
        st.warning,
        "No negative drivers found among phase, enrollment, endpoint, population, or comparator.",
    )

    st.subheader("Top 5 Similar Historical Trials")

    if similar_trials.empty:
        st.info("No similar historical trials found.")
    else:
        st.dataframe(similar_trials, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
