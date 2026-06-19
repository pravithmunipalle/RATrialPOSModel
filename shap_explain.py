import os
import random
import joblib
import pandas as pd
import shap

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

model_pipeline = joblib.load("ra_xgboost_pos_model.pkl")

ONGOING_STATUSES = [
    "RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "NOT_YET_RECRUITING",
]

ALLOWED_EXPLANATION_GROUPS = {
    "phase",
    "enrollment",
    "endpoint_intent",
    "population_segment",
    "comparator_type",
}


def get_ongoing_trials():
    response = (
        supabase
        .table("ra_v1_trials")
        .select("*")
        .in_("status", ONGOING_STATUSES)
        .execute()
    )
    return response.data


def get_labeled_trials():
    response = (
        supabase
        .table("ra_v1_trials")
        .select("*")
        .not_.is_("label", "null")
        .execute()
    )
    return response.data


def make_model_input(trial):
    return pd.DataFrame([{
        "phase": trial.get("phase"),
        "status": trial.get("status"),
        "sponsor": trial.get("sponsor"),
        "enrollment": trial.get("enrollment"),
        "population_segment": trial.get("population_segment"),
        "endpoint_intent": trial.get("endpoint_intent"),
        "comparator_type": trial.get("comparator_type"),
        "primary_completion_year": pd.to_datetime(
            trial.get("primary_completion_date"),
            errors="coerce"
        ).year,
    }])


def get_shap_values(trial):
    X = make_model_input(trial)

    pos = model_pipeline.predict_proba(X)[0][1]

    preprocessor = model_pipeline.named_steps["preprocessor"]
    model = model_pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(X)

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    values = shap_values[0]

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": values,
    })

    shap_df["group"] = shap_df["feature"].apply(feature_group)
    shap_df["abs_value"] = shap_df["shap_value"].abs()

    shap_df = shap_df[
        shap_df["group"].isin(ALLOWED_EXPLANATION_GROUPS)
    ]

    shap_df = shap_df.sort_values("abs_value", ascending=False)

    return pos, shap_df


def feature_group(feature):
    feature = feature.lower()

    if "phase" in feature:
        return "phase"

    if "enrollment" in feature:
        return "enrollment"

    if "endpoint_intent" in feature:
        return "endpoint_intent"

    if "population_segment" in feature:
        return "population_segment"

    if "comparator_type" in feature:
        return "comparator_type"

    return "excluded"


def success_rate_for_category(labeled_df, column, value):
    subset = labeled_df[labeled_df[column] == value]

    if len(subset) == 0:
        return None, 0

    return subset["label"].astype(int).mean(), len(subset)


def enrollment_context(labeled_df, enrollment):
    df = labeled_df.copy()
    df["enrollment"] = pd.to_numeric(df["enrollment"], errors="coerce")
    df = df.dropna(subset=["enrollment"])

    if enrollment is None or df.empty:
        return "Enrollment context is limited because enrollment data is missing."

    success_df = df[df["label"].astype(int) == 1]
    failure_df = df[df["label"].astype(int) == 0]

    success_median = success_df["enrollment"].median()
    failure_median = failure_df["enrollment"].median()
    overall_median = df["enrollment"].median()

    return (
        f"This trial enrolls {enrollment} patients. "
        f"In the labeled training set, successful trials had median enrollment of {success_median:.0f}, "
        f"failed trials had median enrollment of {failure_median:.0f}, "
        f"and the overall median was {overall_median:.0f}."
    )


def category_context(labeled_df, column, value, plain_name):
    rate, n = success_rate_for_category(labeled_df, column, value)

    if rate is None:
        return (
            f"This trial has {plain_name}: {value}. "
            f"This category was not well represented in the labeled training set."
        )

    return (
        f"This trial has {plain_name}: {value}. "
        f"In the labeled training set, trials with this same {plain_name} succeeded {rate:.1%} of the time "
        f"across {n} historical trials."
    )


def readable_group_name(group):
    mapping = {
        "phase": "Trial phase",
        "enrollment": "Enrollment size",
        "endpoint_intent": "Primary endpoint type",
        "population_segment": "RA patient population",
        "comparator_type": "Comparator design",
    }

    return mapping.get(group, group)


def explain_group(trial, labeled_df, group, shap_value):
    direction = "pushed the POS up" if shap_value > 0 else "pushed the POS down"

    if group == "phase":
        context = category_context(
            labeled_df,
            "phase",
            trial.get("phase"),
            "phase"
        )

    elif group == "enrollment":
        context = enrollment_context(
            labeled_df,
            trial.get("enrollment")
        )

    elif group == "endpoint_intent":
        context = category_context(
            labeled_df,
            "endpoint_intent",
            trial.get("endpoint_intent"),
            "endpoint type"
        )

    elif group == "population_segment":
        context = category_context(
            labeled_df,
            "population_segment",
            trial.get("population_segment"),
            "patient population"
        )

    elif group == "comparator_type":
        context = category_context(
            labeled_df,
            "comparator_type",
            trial.get("comparator_type"),
            "comparator type"
        )

    else:
        return None

    return f"{readable_group_name(group)} {direction}. {context}"


def build_explanation(trial, shap_df, labeled_trials):
    labeled_df = pd.DataFrame(labeled_trials)

    groups_seen = set()
    positive = []
    negative = []

    for _, row in shap_df.iterrows():
        group = row["group"]

        if group in groups_seen:
            continue

        groups_seen.add(group)

        sentence = explain_group(
            trial,
            labeled_df,
            group,
            row["shap_value"]
        )

        if sentence is None:
            continue

        if row["shap_value"] > 0:
            positive.append(sentence)
        else:
            negative.append(sentence)

    return positive, negative


def confidence_text(pos):
    confidence = abs(pos - 0.5) * 2

    if confidence >= 0.70:
        return "high confidence"

    if confidence >= 0.40:
        return "moderate confidence"

    return "low confidence"


def missing_data(trial):
    fields = [
        "phase",
        "enrollment",
        "population_segment",
        "endpoint_intent",
        "comparator_type",
        "intervention_names",
    ]

    missing = []

    for field in fields:
        value = trial.get(field)

        if value is None or value == "" or value == "UNKNOWN":
            missing.append(field)

    return missing


def main():
    ongoing_trials = get_ongoing_trials()
    labeled_trials = get_labeled_trials()

    if not ongoing_trials:
        print("No ongoing trials found.")
        return

    trial = random.choice(ongoing_trials)

    pos, shap_df = get_shap_values(trial)

    positive, negative = build_explanation(
        trial,
        shap_df,
        labeled_trials
    )

    missing = missing_data(trial)

    print("\n========================================")
    print("SELECTED TRIAL")
    print("========================================")
    print("NCT:", trial.get("nct_id"))
    print("Title:", trial.get("title"))
    print("Drug:", trial.get("intervention_names"))
    print("Status:", trial.get("status"))
    print("Phase:", trial.get("phase"))
    print("Enrollment:", trial.get("enrollment"))
    print("Endpoint:", trial.get("endpoint_intent"))
    print("Population:", trial.get("population_segment"))
    print("Comparator:", trial.get("comparator_type"))

    print("\n========================================")
    print("MODEL PREDICTION")
    print("========================================")
    print(f"Predicted Probability of Success: {pos:.1%}")
    print(f"Model Confidence: {confidence_text(pos)}")

    print("\n========================================")
    print("MODEL DRIVERS")
    print("========================================")

    print("\nFactors Supporting Higher POS:")
    if positive:
        for item in positive:
            print(" +", item)
    else:
        print(" None among phase, enrollment, endpoint, population, or comparator.")

    print("\nFactors Lowering POS:")
    if negative:
        for item in negative:
            print(" -", item)
    else:
        print(" None among phase, enrollment, endpoint, population, or comparator.")


if __name__ == "__main__":
    main()