import os
import random
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

ONGOING_STATUSES = [
    "RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "NOT_YET_RECRUITING",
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


def get_labeled_historical_trials():
    response = (
        supabase
        .table("ra_v1_trials")
        .select("*")
        .not_.is_("label", "null")
        .execute()
    )
    return response.data


def enrollment_similarity(target_enrollment, historical_enrollment):
    if target_enrollment is None or historical_enrollment is None:
        return 0

    diff = abs(target_enrollment - historical_enrollment)

    if diff <= 50:
        return 3
    elif diff <= 150:
        return 2
    elif diff <= 300:
        return 1
    else:
        return 0


def calculate_similarity(target, historical):
    score = 0
    reasons = []

    if target.get("phase") == historical.get("phase"):
        score += 3
        reasons.append("same phase")

    if target.get("endpoint_intent") == historical.get("endpoint_intent"):
        score += 3
        reasons.append("same endpoint type")

    if target.get("population_segment") == historical.get("population_segment"):
        score += 3
        reasons.append("same RA population segment")

    if target.get("comparator_type") == historical.get("comparator_type"):
        score += 2
        reasons.append("same comparator design")

    enrollment_points = enrollment_similarity(
        target.get("enrollment"),
        historical.get("enrollment")
    )

    if enrollment_points > 0:
        score += enrollment_points
        reasons.append("similar enrollment size")

    return score, ", ".join(reasons)


def find_similar_trials(target_trial, historical_trials, top_n=5):
    rows = []

    for trial in historical_trials:
        score, reasons = calculate_similarity(target_trial, trial)

        rows.append({
            "nct_id": trial.get("nct_id"),
            "title": trial.get("title"),
            "phase": trial.get("phase"),
            "enrollment": trial.get("enrollment"),
            "endpoint_intent": trial.get("endpoint_intent"),
            "population_segment": trial.get("population_segment"),
            "comparator_type": trial.get("comparator_type"),
            "label": "Success" if trial.get("label") == 1 else "Failure",
            "similarity_score": score,
            "why_similar": reasons,
        })

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    return df.sort_values("similarity_score", ascending=False).head(top_n)


def main():
    ongoing_trials = get_ongoing_trials()
    historical_trials = get_labeled_historical_trials()

    print("Ongoing trials:", len(ongoing_trials))
    print("Labeled historical trials:", len(historical_trials))

    if not ongoing_trials:
        print("No ongoing trials found.")
        return

    if not historical_trials:
        print("No labeled historical trials found.")
        return

    target_trial = random.choice(ongoing_trials)

    print("\n========================================")
    print("TARGET ONGOING TRIAL")
    print("========================================")
    print("NCT:", target_trial.get("nct_id"))
    print("Title:", target_trial.get("title"))
    print("Drug:", target_trial.get("intervention_names"))
    print("Status:", target_trial.get("status"))
    print("Phase:", target_trial.get("phase"))
    print("Enrollment:", target_trial.get("enrollment"))
    print("Endpoint:", target_trial.get("endpoint_intent"))
    print("Population:", target_trial.get("population_segment"))
    print("Comparator:", target_trial.get("comparator_type"))

    similar = find_similar_trials(
        target_trial,
        historical_trials,
        top_n=5
    )

    print("\n========================================")
    print("TOP 5 SIMILAR HISTORICAL TRIALS")
    print("========================================")

    if similar.empty:
        print("No similar trials found.")
    else:
        print(similar.to_string(index=False))


if __name__ == "__main__":
    main()