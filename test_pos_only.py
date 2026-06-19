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

response = (
    supabase
    .table("ra_v1_trials")
    .select("*")
    .in_("status", ONGOING_STATUSES)
    .execute()
)

trials = response.data

print("Ongoing trials found:", len(trials))

trial = random.choice(trials)

X = pd.DataFrame([{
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

pos = model.predict_proba(X)[0][1]

print("\nSelected Trial")
print("NCT:", trial.get("nct_id"))
print("Title:", trial.get("title"))
print("Status:", trial.get("status"))
print("Drug:", trial.get("intervention_names"))
print("Phase:", trial.get("phase"))
print("Enrollment:", trial.get("enrollment"))

print("\nModel POS Result")
print(f"Probability of Success: {pos:.2%}")