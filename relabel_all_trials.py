import os
import re
from collections import defaultdict

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

LABELABLE_STATUSES = [
    "COMPLETED",
    "TERMINATED",
    "WITHDRAWN",
    "SUSPENDED",
]

ONGOING_STATUSES = [
    "RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "NOT_YET_RECRUITING",
    "ENROLLING_BY_INVITATION",
]


def get_all_ra_v1_trials():
    all_rows = []
    start = 0
    batch_size = 500

    while True:
        response = (
            supabase
            .table("ra_v1_trials")
            .select("nct_id,status,title,primary_outcome")
            .range(start, start + batch_size - 1)
            .execute()
        )

        rows = response.data

        if not rows:
            break

        all_rows.extend(rows)
        start += batch_size

    return all_rows


def get_all_evidence():
    all_rows = []
    start = 0
    batch_size = 1000

    while True:
        response = (
            supabase
            .table("trial_evidence")
            .select("*")
            .range(start, start + batch_size - 1)
            .execute()
        )

        rows = response.data

        if not rows:
            break

        all_rows.extend(rows)
        start += batch_size

    return all_rows


def group_evidence_by_trial(evidence_rows):
    grouped = defaultdict(list)

    for row in evidence_rows:
        grouped[row["nct_id"]].append(row)

    return grouped


def text_clean(text):
    return (text or "").lower()


def has_primary_context(text):
    text = text_clean(text)

    terms = [
        "primary endpoint",
        "primary outcome",
        "primary efficacy",
        "primary measure",
        "primary analysis",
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
        "haq",
        "health assessment questionnaire",
        "radiographic",
        "sharp score",
        "mtss",
        "remission",
    ]

    return any(term in text for term in terms)


def extract_p_values(text):
    text = text_clean(text)

    patterns = [
        r"pvalue['\"]?\s*:\s*['\"]?([<>]?\s*0?\.\d+)",
        r"p-value\s*[=:<]\s*([0]?\.\d+)",
        r"p\s*[=:<]\s*([0]?\.\d+)",
        r"p\s*<\s*([0]?\.\d+)",
    ]

    p_values = []

    for pattern in patterns:
        matches = re.findall(pattern, text)

        for match in matches:
            raw = match.replace(" ", "")
            raw = raw.replace("<", "")

            try:
                p_values.append(float(raw))
            except ValueError:
                pass

    return p_values


def score_evidence_text(text):
    text = text_clean(text)

    primary_context = has_primary_context(text)

    strong_failure = [
        "did not meet the primary endpoint",
        "did not meet its primary endpoint",
        "failed to meet the primary endpoint",
        "failed to meet its primary endpoint",
        "primary endpoint was not met",
        "primary endpoint was not achieved",
        "no statistically significant difference",
        "lack of efficacy",
        "terminated for futility",
        "futility",
    ]

    strong_success = [
        "met the primary endpoint",
        "met its primary endpoint",
        "primary endpoint was met",
        "achieved the primary endpoint",
        "achieved its primary endpoint",
        "primary endpoint was achieved",
        "statistically significant improvement",
        "statistically significant difference",
        "significantly greater",
        "significantly improved",
        "superior to placebo",
        "superiority",
    ]

    for phrase in strong_failure:
        if phrase in text and primary_context:
            return {
                "label": 0,
                "confidence": 0.9,
                "reason": f"Strong failure phrase with primary context: {phrase}"
            }

    for phrase in strong_success:
        if phrase in text and primary_context:
            return {
                "label": 1,
                "confidence": 0.85,
                "reason": f"Strong success phrase with primary context: {phrase}"
            }

    p_values = extract_p_values(text)

    if primary_context and p_values:
        best_p = min(p_values)

        if best_p < 0.05:
            return {
                "label": 1,
                "confidence": 0.7,
                "reason": f"Primary-context evidence with significant p-value: {best_p}"
            }

        if best_p >= 0.05:
            return {
                "label": 0,
                "confidence": 0.7,
                "reason": f"Primary-context evidence with non-significant p-value: {best_p}"
            }

    if "withdrawn" in text and ("enrollment" in text or "recruitment" in text):
        return {
            "label": 0,
            "confidence": 0.55,
            "reason": "Withdrawn due to enrollment/recruitment issue"
        }

    return {
        "label": None,
        "confidence": None,
        "reason": "No clear success/failure evidence"
    }


def source_weight(source_type):
    source_type = source_type or ""

    if source_type == "clinicaltrials.gov":
        return 1.0

    if source_type == "aact":
        return 1.0

    if source_type == "pubmed":
        return 0.9

    if source_type == "company_press_release":
        return 0.85

    return 0.6


def classify_trial_from_evidence(evidence_list):
    candidates = []

    for evidence in evidence_list:
        text = evidence.get("evidence_text") or ""
        source_type = evidence.get("source_type")
        category = evidence.get("evidence_category")
        source_url = evidence.get("source_url")

        scored = score_evidence_text(text)

        if scored["label"] is None:
            continue

        adjusted_confidence = scored["confidence"] * source_weight(source_type)

        candidates.append({
            "label": scored["label"],
            "confidence": adjusted_confidence,
            "source_type": source_type,
            "category": category,
            "source_url": source_url,
            "reason": scored["reason"],
        })

    if not candidates:
        return {
            "label": None,
            "label_source": None,
            "label_notes": "Unknown: no clear success/failure evidence across collected sources.",
            "label_confidence": None,
        }

    candidates = sorted(
        candidates,
        key=lambda x: x["confidence"],
        reverse=True
    )

    best = candidates[0]

    # If conflicting labels exist, mention it
    labels_seen = set(c["label"] for c in candidates)

    conflict_note = ""
    if len(labels_seen) > 1:
        conflict_note = " WARNING: conflicting evidence found across sources."

    return {
        "label": best["label"],
        "label_source": best["source_url"],
        "label_notes": (
            f"Relabeled using all collected evidence. "
            f"Best source: {best['source_type']} / {best['category']}. "
            f"Reason: {best['reason']}."
            f"{conflict_note}"
        ),
        "label_confidence": round(best["confidence"], 3),
    }


def clear_ongoing_trial_label(nct_id):
    supabase.table("ra_v1_trials").update({
        "label": None,
        "label_source": None,
        "label_notes": "No label assigned because trial is ongoing/not final; prediction target only.",
        "label_confidence": None,
    }).eq("nct_id", nct_id).execute()


def update_trial_label(nct_id, result):
    supabase.table("ra_v1_trials").update({
        "label": result["label"],
        "label_source": result["label_source"],
        "label_notes": result["label_notes"],
        "label_confidence": result["label_confidence"],
    }).eq("nct_id", nct_id).execute()


def main():
    trials = get_all_ra_v1_trials()
    evidence_rows = get_all_evidence()
    evidence_by_trial = group_evidence_by_trial(evidence_rows)

    print("Trials:", len(trials))
    print("Evidence rows:", len(evidence_rows))
    print("Trials with evidence:", len(evidence_by_trial))

    successes = 0
    failures = 0
    unknowns = 0
    cleared_ongoing = 0

    for trial in trials:
        nct_id = trial["nct_id"]
        status = trial.get("status")

        if status in ONGOING_STATUSES:
            clear_ongoing_trial_label(nct_id)
            cleared_ongoing += 1
            print("CLEARED ONGOING:", nct_id)
            continue

        if status not in LABELABLE_STATUSES:
            clear_ongoing_trial_label(nct_id)
            cleared_ongoing += 1
            print("CLEARED NON-LABELABLE:", nct_id, status)
            continue

        evidence_list = evidence_by_trial.get(nct_id, [])

        result = classify_trial_from_evidence(evidence_list)

        update_trial_label(nct_id, result)

        if result["label"] == 1:
            successes += 1
            print("SUCCESS:", nct_id)
        elif result["label"] == 0:
            failures += 1
            print("FAILURE:", nct_id)
        else:
            unknowns += 1
            print("UNKNOWN:", nct_id)

    print("\nDone.")
    print("Successes:", successes)
    print("Failures:", failures)
    print("Unknowns:", unknowns)
    print("Cleared ongoing/non-labelable:", cleared_ongoing)


if __name__ == "__main__":
    main()