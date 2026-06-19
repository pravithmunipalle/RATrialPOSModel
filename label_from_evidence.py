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


def classify_text(text):
    text = (text or "").lower()

    failure_patterns = [
        r"did not meet (its|the)? primary endpoint",
        r"failed to meet (its|the)? primary endpoint",
        r"primary endpoint was not met",
        r"primary endpoint was not achieved",
        r"no statistically significant difference",
        r"lack of efficacy",
        r"terminated.*futility",
        r"futility",
    ]

    success_patterns = [
        r"met (its|the)? primary endpoint",
        r"primary endpoint was met",
        r"achieved (its|the)? primary endpoint",
        r"primary endpoint was achieved",
        r"statistically significant improvement",
        r"statistically significant difference",
    ]

    for pattern in failure_patterns:
        if re.search(pattern, text):
            return 0, pattern

    for pattern in success_patterns:
        if re.search(pattern, text):
            return 1, pattern

    return None, None


def classify_trial(evidence_list):
    # Prioritize more direct evidence first
    priority = {
        "TERMINATION_REASON": 1,
        "POSTED_RESULTS": 2,
        "OUTCOME_DEFINITIONS": 3,
        "TRIAL_DESIGN": 4,
        "ARMS_INTERVENTIONS": 5,
        "ELIGIBILITY": 6,
    }

    evidence_list = sorted(
        evidence_list,
        key=lambda row: priority.get(row.get("evidence_category"), 99)
    )

    for evidence in evidence_list:
        category = evidence.get("evidence_category")
        text = evidence.get("evidence_text") or ""

        label, matched_pattern = classify_text(text)

        if label is not None:
            return {
                "label": label,
                "label_source": evidence.get("source_url"),
                "label_notes": (
                    f"Auto-labeled from {category}. "
                    f"Matched pattern: {matched_pattern}"
                ),
                "label_confidence": 0.7
            }

    return {
        "label": None,
        "label_source": None,
        "label_notes": "Unknown: no clear primary endpoint success/failure phrase found in collected evidence.",
        "label_confidence": None
    }


def update_trial(nct_id, result):
    supabase.table("ra_v1_trials").update({
        "label": result["label"],
        "label_source": result["label_source"],
        "label_notes": result["label_notes"],
        "label_confidence": result["label_confidence"],
    }).eq("nct_id", nct_id).execute()


def main():
    evidence_rows = get_all_evidence()

    print("Evidence rows:", len(evidence_rows))

    grouped = group_evidence_by_trial(evidence_rows)

    print("Trials with evidence:", len(grouped))

    labeled = 0
    unknown = 0

    for nct_id, evidence_list in grouped.items():
        result = classify_trial(evidence_list)

        update_trial(nct_id, result)

        if result["label"] is None:
            unknown += 1
            print("UNKNOWN:", nct_id)
        else:
            labeled += 1
            print("LABELED:", nct_id, result["label"])

    print("Done.")
    print("Labeled:", labeled)
    print("Unknown:", unknown)


if __name__ == "__main__":
    main()