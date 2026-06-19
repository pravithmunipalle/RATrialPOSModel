import os
import random
import joblib
import pandas as pd

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

model = joblib.load("ra_xgboost_pos_model.pkl")

ONGOING_STATUSES = [
    "RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "NOT_YET_RECRUITING"
]


def get_ongoing_trials():
    response = (
        supabase
        .table("ra_v1_trials")
        .select("*")
        .in_("status", ONGOING_STATUSES)
        .execute()
    )

    return response.data


def explain(trial, pos):
    positives = []
    negatives = []

    phase = str(trial.get("phase") or "").upper()

    enrollment = trial.get("enrollment")
    segment = trial.get("population_segment")
    endpoint = trial.get("endpoint_intent")
    comparator = trial.get("comparator_type")

    if enrollment:
        if enrollment >= 500:
            positives.append(
                f"Large enrollment ({enrollment})"
            )

        elif enrollment < 100:
            negatives.append(
                f"Small enrollment ({enrollment})"
            )

    if "PHASE 3" in phase or "PHASE3" in phase:
        positives.append("Phase 3 trial")

    elif "PHASE 2" in phase or "PHASE2" in phase:
        negatives.append("Phase 2 trial")

    if comparator == "VS_PLACEBO":
        positives.append(
            "Placebo comparator"
        )

    if comparator == "VS_ACTIVE_CONTROL":
        negatives.append(
            "Active comparator"
        )

    if segment in [
        "TNF_IR",
        "BIOLOGIC_IR",
        "DIFFICULT_TO_TREAT"
    ]:
        negatives.append(
            f"Hard patient population ({segment})"
        )

    if endpoint in [
        "REMISSION",
        "STRUCTURAL_RADIOGRAPHIC"
    ]:
        negatives.append(
            f"Hard endpoint ({endpoint})"
        )

    return positives, negatives


trials = get_ongoing_trials()

print(f"\nFound {len(trials)} ongoing trials.\n")

trial = random.choice(trials)

print("========================================")
print("SELECTED TRIAL")
print("========================================")

print("NCT:", trial.get("nct_id"))
print("Title:", trial.get("title"))
print("Status:", trial.get("status"))
print("Phase:", trial.get("phase"))
print("Enrollment:", trial.get("enrollment"))
print("Sponsor:", trial.get("sponsor"))
print("Intervention:", trial.get("intervention_names"))

input_df = pd.DataFrame([{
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

pos = model.predict_proba(input_df)[0][1]

print("\n========================================")
print("PREDICTION")
print("========================================")

print(f"POS = {round(pos * 100, 1)}%")

positives, negatives = explain(
    trial,
    pos
)

print("\nPositive Drivers")

for p in positives:
    print(" +", p)

print("\nNegative Drivers")

for n in negatives:
    print(" -", n)

print("\n========================================")