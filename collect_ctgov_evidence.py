import os
import requests
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

CTGOV_BASE = "https://clinicaltrials.gov/api/v2/studies"


def get_v1_trials(limit=500):
    response = (
        supabase
        .table("ra_v1_trials")
        .select("nct_id,title,status")
        .in_("status", ["COMPLETED", "TERMINATED", "WITHDRAWN"])
        .limit(limit)
        .execute()
    )
    return response.data


def fetch_ctgov_study(nct_id):
    url = f"{CTGOV_BASE}/{nct_id}"
    response = requests.get(url)

    if response.status_code != 200:
        print("Failed to fetch:", nct_id, response.status_code)
        return None

    return response.json()


def save_evidence(nct_id, category, text):
    if not text:
        return

    row = {
        "nct_id": nct_id,
        "source_type": "clinicaltrials.gov",
        "source_url": f"https://clinicaltrials.gov/study/{nct_id}",
        "evidence_category": category,
        "evidence_text": text
    }

    supabase.table("trial_evidence").insert(row).execute()


def collect_evidence_for_trial(nct_id):
    study = fetch_ctgov_study(nct_id)

    if not study:
        return

    protocol = study.get("protocolSection", {})
    results = study.get("resultsSection", {})

    outcomes = protocol.get("outcomesModule", {})
    status = protocol.get("statusModule", {})
    design = protocol.get("designModule", {})
    arms = protocol.get("armsInterventionsModule", {})
    eligibility = protocol.get("eligibilityModule", {})

    # 1. Primary and secondary endpoint definitions
    save_evidence(
        nct_id,
        "OUTCOME_DEFINITIONS",
        str(outcomes)
    )

    # 2. Posted results / outcome results
    if results:
        save_evidence(
            nct_id,
            "POSTED_RESULTS",
            str(results)
        )

    # 3. Termination reason
    why_stopped = status.get("whyStopped")
    if why_stopped:
        save_evidence(
            nct_id,
            "TERMINATION_REASON",
            why_stopped
        )

    # 4. Arms and interventions
    save_evidence(
        nct_id,
        "ARMS_INTERVENTIONS",
        str(arms)
    )

    # 5. Trial design
    save_evidence(
        nct_id,
        "TRIAL_DESIGN",
        str(design)
    )

    # 6. Eligibility criteria
    eligibility_text = eligibility.get("eligibilityCriteria")
    if eligibility_text:
        save_evidence(
            nct_id,
            "ELIGIBILITY",
            eligibility_text
        )


def main():
    trials = get_v1_trials(limit=500)

    print("Trials to collect evidence for:", len(trials))

    for trial in trials:
        nct_id = trial["nct_id"]

        collect_evidence_for_trial(nct_id)

        print("Collected evidence:", nct_id)

    print("Done collecting ClinicalTrials.gov evidence.")


if __name__ == "__main__":
    main()