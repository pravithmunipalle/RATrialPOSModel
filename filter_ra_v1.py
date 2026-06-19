import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)


def get_all_trials():
    all_rows = []
    start = 0
    batch_size = 250

    columns = (
        "nct_id,title,status,phase,sponsor,enrollment,study_type,"
        "conditions,interventions,primary_outcomes,eligibility_criteria,"
        "dates,full_clinicaltrials_json"
    )

    while True:
        print(f"Fetching rows {start} to {start + batch_size - 1}")

        response = (
            supabase
            .table("trials")
            .select(columns)
            .range(start, start + batch_size - 1)
            .execute()
        )

        rows = response.data

        if not rows:
            break

        all_rows.extend(rows)
        start += batch_size

    return all_rows


def safe_lower(value):
    if value is None:
        return ""
    return str(value).lower()


def make_text_blob(trial):
    parts = [
        trial.get("title"),
        trial.get("conditions"),
        trial.get("eligibility_criteria"),
        trial.get("phase"),
        trial.get("study_type"),
    ]

    interventions = trial.get("interventions") or []
    for item in interventions:
        parts.append(item.get("name"))
        parts.append(item.get("description"))
        parts.append(item.get("type"))

    outcomes = trial.get("primary_outcomes") or []
    for outcome in outcomes:
        parts.append(outcome.get("measure"))
        parts.append(outcome.get("description"))
        parts.append(outcome.get("timeFrame"))

    return " ".join([str(p) for p in parts if p]).lower()


def extract_intervention_names(interventions):
    names = []

    for item in interventions or []:
        name = item.get("name")
        if name:
            names.append(name)

    return ", ".join(names) if names else None


def extract_intervention_types(interventions):
    types = []

    for item in interventions or []:
        intervention_type = item.get("type")
        if intervention_type:
            types.append(intervention_type)

    return ", ".join(sorted(set(types))) if types else None


def extract_primary_outcome(primary_outcomes):
    values = []

    for outcome in primary_outcomes or []:
        measure = outcome.get("measure")
        time_frame = outcome.get("timeFrame")

        if measure and time_frame:
            values.append(f"{measure} at {time_frame}")
        elif measure:
            values.append(measure)

    return "; ".join(values) if values else None


def is_interventional(trial):
    return trial.get("study_type") == "INTERVENTIONAL"


def is_ra_only(trial):
    text = make_text_blob(trial)

    if "rheumatoid arthritis" not in text and "rheumatoid" not in text:
        return False

    excluded = [
        "psoriatic arthritis",
        "axial spondyloarthritis",
        "ankylosing spondylitis",
        "systemic lupus",
        " lupus ",
        "osteoarthritis",
        "fibromyalgia",
        "juvenile idiopathic arthritis",
        "juvenile rheumatoid arthritis",
        "jia",
        "atopic dermatitis",
        "crohn",
        "ulcerative colitis",
    ]

    return not any(term in text for term in excluded)


def is_allowed_phase(trial):
    phase = safe_lower(trial.get("phase"))

    allowed = [
        "phase1",
        "phase 1",
        "phase1/phase2",
        "phase 1/phase 2",
        "phase2",
        "phase 2",
        "phase2/phase3",
        "phase 2/phase 3",
        "phase3",
        "phase 3",
        "phase 4",
    ]

    return any(term in phase for term in allowed)


def is_drug_or_biologic(trial):
    interventions = trial.get("interventions") or []

    allowed_types = {"DRUG", "BIOLOGICAL"}

    for item in interventions:
        if item.get("type") in allowed_types:
            return True

    text = make_text_blob(trial)

    drug_keywords = [
        "monoclonal antibody",
        "jak inhibitor",
        "kinase inhibitor",
        "tnf",
        "anti-tnf",
        "il-6",
        "interleukin",
        "abatacept",
        "adalimumab",
        "etanercept",
        "infliximab",
        "golimumab",
        "certolizumab",
        "tocilizumab",
        "sarilumab",
        "rituximab",
        "tofacitinib",
        "baricitinib",
        "upadacitinib",
        "filgotinib",
        "methotrexate",
        "dmard",
        "biologic",
    ]

    return any(term in text for term in drug_keywords)


def is_adult_trial(trial):
    text = make_text_blob(trial)

    pediatric_terms = [
        "children",
        "pediatric",
        "paediatric",
        "juvenile",
        "adolescent",
        "under 18",
        "younger than 18",
    ]

    if any(term in text for term in pediatric_terms):
        return False

    return True


def is_systemic_trial(trial):
    text = make_text_blob(trial)

    local_exclusions = [
        "intra-articular",
        "intraarticular",
        "joint injection",
        "local injection",
        "single joint",
        "topical",
    ]

    return not any(term in text for term in local_exclusions)


def has_ra_endpoint(trial):
    text = make_text_blob(trial)

    endpoint_terms = [
        "acr20",
        "acr 20",
        "acr50",
        "acr 50",
        "acr70",
        "acr 70",
        "das28",
        "disease activity score",
        "cdai",
        "sdai",
        "remission",
        "haq",
        "health assessment questionnaire",
        "radiographic",
        "sharp score",
        "mtss",
        "low disease activity",
        "swollen joint",
        "tender joint",
        "crp",
        "esr",
    ]

    return any(term in text for term in endpoint_terms)


def classify_population_segment(trial):
    text = make_text_blob(trial)

    if "methotrexate naive" in text or "methotrexate-naive" in text or "mtx naive" in text:
        return "MTX_NAIVE"

    if "methotrexate inadequate" in text or "mtx-ir" in text or "mtx ir" in text:
        return "MTX_IR"

    if "csdmard inadequate" in text or "csdmard-ir" in text:
        return "CSDMARD_IR"

    if "tnf inadequate" in text or "anti-tnf inadequate" in text or "tnf-ir" in text:
        return "TNF_IR"

    if "biologic inadequate" in text or "bdmard-ir" in text or "biologic-ir" in text:
        return "BIOLOGIC_IR"

    if "difficult to treat" in text or "refractory" in text:
        return "DIFFICULT_TO_TREAT"

    return "GENERAL_RA"


def classify_endpoint_intent(trial):
    primary = extract_primary_outcome(trial.get("primary_outcomes")) or ""
    text = primary.lower()

    if "acr20" in text or "acr 20" in text or "acr50" in text or "acr70" in text:
        return "SYMPTOM_RESPONSE"

    if "das28" in text or "disease activity score" in text or "cdai" in text or "sdai" in text:
        return "DISEASE_ACTIVITY"

    if "remission" in text:
        return "REMISSION"

    if "haq" in text or "health assessment questionnaire" in text:
        return "FUNCTIONAL"

    if "radiographic" in text or "sharp" in text or "mtss" in text:
        return "STRUCTURAL_RADIOGRAPHIC"

    if "steroid" in text or "corticosteroid" in text:
        return "STEROID_SPARING"

    if "safety" in text or "adverse event" in text or "tolerability" in text:
        return "SAFETY_TOLERABILITY"

    return "UNKNOWN"


def classify_comparator(trial):
    text = make_text_blob(trial)

    if "placebo" in text:
        return "VS_PLACEBO"

    if "methotrexate" in text or "mtx" in text:
        return "VS_MTX_OR_BACKGROUND_MTX"

    active_controls = [
        "adalimumab",
        "etanercept",
        "infliximab",
        "tocilizumab",
        "abatacept",
        "rituximab",
    ]

    if any(term in text for term in active_controls):
        return "VS_ACTIVE_CONTROL"

    return "UNKNOWN"


def insert_trial(trial):
    dates = trial.get("dates") or {}

    row = {
        "nct_id": trial.get("nct_id"),
        "title": trial.get("title"),
        "status": trial.get("status"),
        "phase": trial.get("phase"),
        "sponsor": trial.get("sponsor"),
        "enrollment": trial.get("enrollment"),
        "study_type": trial.get("study_type"),
        "conditions": trial.get("conditions"),
        "intervention_names": extract_intervention_names(trial.get("interventions")),
        "intervention_types": extract_intervention_types(trial.get("interventions")),
        "primary_outcome": extract_primary_outcome(trial.get("primary_outcomes")),
        "eligibility_criteria": trial.get("eligibility_criteria"),
        "start_date": dates.get("start_date"),
        "primary_completion_date": dates.get("primary_completion_date"),
        "population_segment": classify_population_segment(trial),
        "endpoint_intent": classify_endpoint_intent(trial),
        "comparator_type": classify_comparator(trial),
        "label": None,
        "label_source": None,
        "label_notes": None,
        "full_clinicaltrials_json": trial.get("full_clinicaltrials_json"),
    }

    supabase.table("ra_v1_trials").upsert(
        row,
        on_conflict="nct_id"
    ).execute()


def main():
    trials = get_all_trials()

    print("Raw trials:", len(trials))

    kept = 0
    skipped = 0

    for trial in trials:
        if not is_interventional(trial):
            skipped += 1
            continue

        if not is_ra_only(trial):
            skipped += 1
            continue

        if not is_allowed_phase(trial):
            skipped += 1
            continue

        if not is_drug_or_biologic(trial):
            skipped += 1
            continue

        if not is_adult_trial(trial):
            skipped += 1
            continue

        if not is_systemic_trial(trial):
            skipped += 1
            continue

        if not has_ra_endpoint(trial):
            skipped += 1
            continue

        insert_trial(trial)
        kept += 1
        print("Kept:", trial.get("nct_id"))

    print("Done.")
    print("Kept:", kept)
    print("Skipped:", skipped)


if __name__ == "__main__":
    main()