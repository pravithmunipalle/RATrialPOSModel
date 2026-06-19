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


def get_posted_results_evidence():
    all_rows = []
    start = 0
    batch_size = 1000

    while True:
        response = (
            supabase
            .table("trial_evidence")
            .select("*")
            .eq("evidence_category", "POSTED_RESULTS")
            .range(start, start + batch_size - 1)
            .execute()
        )

        rows = response.data

        if not rows:
            break

        all_rows.extend(rows)
        start += batch_size

    return all_rows


def get_trial(nct_id):
    response = (
        supabase
        .table("ra_v1_trials")
        .select("nct_id,label,primary_outcome")
        .eq("nct_id", nct_id)
        .limit(1)
        .execute()
    )

    if not response.data:
        return None

    return response.data[0]


def extract_p_values(text):
    """
    Finds p-values in messy ClinicalTrials.gov text.

    Examples it tries to catch:
    pValue': '0.003'
    pValue: 0.003
    p-value < 0.001
    p = 0.04
    """
    text = text.lower()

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

            less_than = raw.startswith("<")
            raw = raw.replace("<", "")

            try:
                value = float(raw)
                p_values.append((value, less_than))
            except ValueError:
                pass

    return p_values


def has_primary_like_language(text):
    text = text.lower()

    primary_terms = [
        "primaryoutcomes",
        "primary outcome",
        "primary endpoint",
        "primary efficacy",
        "primary measure",
    ]

    return any(term in text for term in primary_terms)


def has_success_signal(text):
    text = text.lower()

    success_terms = [
        "statistically significant",
        "significant improvement",
        "significantly greater",
        "significantly improved",
        "superior to placebo",
        "superiority",
    ]

    return any(term in text for term in success_terms)


def has_failure_signal(text):
    text = text.lower()

    failure_terms = [
        "not statistically significant",
        "no statistically significant",
        "not significant",
        "failed",
        "did not meet",
        "was not met",
    ]

    return any(term in text for term in failure_terms)


def classify_structured_result(evidence_text):
    text = evidence_text or ""
    lower = text.lower()

    primary_like = has_primary_like_language(lower)
    p_values = extract_p_values(lower)

    # Strong failure language wins first
    if has_failure_signal(lower) and primary_like:
        return 0, "Structured posted results contained failure language tied to primary outcome."

    # Strong success language
    if has_success_signal(lower) and primary_like:
        return 1, "Structured posted results contained success/significance language tied to primary outcome."

    # P-value logic
    if primary_like and p_values:
        best_p = min([p[0] for p in p_values])

        if best_p < 0.05:
            return 1, f"Primary-like posted results contained significant p-value: {best_p}"

        if best_p >= 0.05:
            return 0, f"Primary-like posted results contained non-significant p-value: {best_p}"

    return None, "No clear structured success/failure signal found."


def update_trial_label(nct_id, label, notes):
    supabase.table("ra_v1_trials").update({
        "label": label,
        "label_source": f"https://clinicaltrials.gov/study/{nct_id}",
        "label_notes": notes,
        "label_confidence": 0.65
    }).eq("nct_id", nct_id).execute()


def main():
    evidence_rows = get_posted_results_evidence()

    print("POSTED_RESULTS evidence rows:", len(evidence_rows))

    labeled_success = 0
    labeled_failure = 0
    skipped_already_labeled = 0
    unknown = 0

    grouped = defaultdict(list)

    for row in evidence_rows:
        grouped[row["nct_id"]].append(row)

    print("Trials with POSTED_RESULTS:", len(grouped))

    for nct_id, rows in grouped.items():
        trial = get_trial(nct_id)

        if not trial:
            continue

        # Do not overwrite existing 0 labels from clear failure/futility rules.
        # Only try to label trials that are still NULL.
        if trial.get("label") is not None:
            skipped_already_labeled += 1
            continue

        combined_text = "\n\n".join([
            row.get("evidence_text") or "" for row in rows
        ])

        label, notes = classify_structured_result(combined_text)

        if label is None:
            unknown += 1
            print("UNKNOWN:", nct_id)
            continue

        update_trial_label(nct_id, label, notes)

        if label == 1:
            labeled_success += 1
            print("SUCCESS:", nct_id, notes)
        elif label == 0:
            labeled_failure += 1
            print("FAILURE:", nct_id, notes)

    print("Done.")
    print("New successes:", labeled_success)
    print("New failures:", labeled_failure)
    print("Skipped already labeled:", skipped_already_labeled)
    print("Still unknown:", unknown)


if __name__ == "__main__":
    main()