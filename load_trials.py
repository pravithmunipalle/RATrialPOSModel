import os
import time
import requests

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

BASE_URL = "https://clinicaltrials.gov/api/v2/studies"


def fetch_all_ra_trials():
    all_studies = []
    next_page_token = None

    while True:
        params = {
            "query.cond": "Rheumatoid Arthritis",
            "pageSize": 100
        }

        if next_page_token:
            params["pageToken"] = next_page_token

        response = requests.get(BASE_URL, params=params)

        if response.status_code != 200:
            print("Error:", response.status_code)
            print(response.text)
            break

        data = response.json()
        studies = data.get("studies", [])

        all_studies.extend(studies)

        print(f"Fetched {len(studies)} studies. Total so far: {len(all_studies)}")

        next_page_token = data.get("nextPageToken")

        if not next_page_token:
            break

        time.sleep(0.2)

    return all_studies


def extract_trial_row(study):
    protocol = study.get("protocolSection", {})

    ident = protocol.get("identificationModule", {})
    status_mod = protocol.get("statusModule", {})
    sponsor_mod = protocol.get("sponsorCollaboratorsModule", {})
    design_mod = protocol.get("designModule", {})
    conditions_mod = protocol.get("conditionsModule", {})
    arms_mod = protocol.get("armsInterventionsModule", {})
    outcomes_mod = protocol.get("outcomesModule", {})
    eligibility_mod = protocol.get("eligibilityModule", {})

    nct_id = ident.get("nctId")
    title = ident.get("briefTitle")
    status = status_mod.get("overallStatus")

    sponsor = sponsor_mod.get("leadSponsor", {}).get("name")

    phases = design_mod.get("phases", [])
    phase = ", ".join(phases) if phases else None

    enrollment = design_mod.get("enrollmentInfo", {}).get("count")

    study_type = design_mod.get("studyType")

    conditions = conditions_mod.get("conditions", [])
    conditions_text = ", ".join(conditions) if conditions else None

    interventions = arms_mod.get("interventions", [])
    arms = arms_mod.get("armGroups", [])

    primary_outcomes = outcomes_mod.get("primaryOutcomes", [])
    secondary_outcomes = outcomes_mod.get("secondaryOutcomes", [])

    eligibility_criteria = eligibility_mod.get("eligibilityCriteria")

    dates = {
        "start_date": status_mod.get("startDateStruct", {}).get("date"),
        "primary_completion_date": status_mod.get(
            "primaryCompletionDateStruct", {}
        ).get("date"),
        "completion_date": status_mod.get("completionDateStruct", {}).get("date"),
        "study_first_submit_date": status_mod.get("studyFirstSubmitDate"),
        "last_update_submit_date": status_mod.get("lastUpdateSubmitDate")
    }

    row = {
        "nct_id": nct_id,
        "title": title,
        "status": status,
        "phase": phase,
        "sponsor": sponsor,
        "enrollment": enrollment,
        "study_type": study_type,
        "conditions": conditions_text,
        "interventions": interventions,
        "arms": arms,
        "primary_outcomes": primary_outcomes,
        "secondary_outcomes": secondary_outcomes,
        "eligibility_criteria": eligibility_criteria,
        "dates": dates,
        "full_clinicaltrials_json": study
    }

    return row


def load_trials_to_supabase():
    studies = fetch_all_ra_trials()

    print(f"Total studies found: {len(studies)}")

    for study in studies:
        row = extract_trial_row(study)

        nct_id = row.get("nct_id")

        if not nct_id:
            continue

        try:
            supabase.table("trials").upsert(
                row,
                on_conflict="nct_id"
            ).execute()

            print("Saved:", nct_id)

        except Exception as e:
            print("Error saving:", nct_id)
            print(e)

    print("Done loading all RA trials.")


if __name__ == "__main__":
    load_trials_to_supabase()