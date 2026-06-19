import os
import time
from dotenv import load_dotenv
from supabase import create_client
from Bio import Entrez

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

# NCBI wants an email attached to API requests
Entrez.email = "pravithmunipalle@berkeley.edu"


def get_all_ra_v1_trials():
    all_rows = []
    start = 0
    batch_size = 500

    while True:
        response = (
            supabase
            .table("ra_v1_trials")
            .select("nct_id,title,sponsor,intervention_names,primary_outcome")
            .range(start, start + batch_size - 1)
            .execute()
        )

        rows = response.data

        if not rows:
            break

        all_rows.extend(rows)
        start += batch_size

    return all_rows


def search_pubmed(query, max_results=5):
    try:
        handle = Entrez.esearch(
            db="pubmed",
            term=query,
            retmax=max_results
        )

        record = Entrez.read(handle)
        handle.close()

        return record.get("IdList", [])

    except Exception as e:
        print("PubMed search error:", query)
        print(e)
        return []


def fetch_pubmed_article(pmid):
    try:
        handle = Entrez.efetch(
            db="pubmed",
            id=pmid,
            rettype="abstract",
            retmode="text"
        )

        text = handle.read()
        handle.close()

        return text

    except Exception as e:
        print("PubMed fetch error:", pmid)
        print(e)
        return None


def evidence_already_exists(nct_id, pmid):
    response = (
        supabase
        .table("trial_evidence")
        .select("id")
        .eq("nct_id", nct_id)
        .eq("source_type", "pubmed")
        .eq("source_url", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/")
        .limit(1)
        .execute()
    )

    return len(response.data) > 0


def save_evidence(nct_id, pmid, text):
    if not text:
        return False

    if evidence_already_exists(nct_id, pmid):
        print("Already saved:", nct_id, pmid)
        return False

    row = {
        "nct_id": nct_id,
        "source_type": "pubmed",
        "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        "evidence_category": "PUBMED_ABSTRACT",
        "evidence_text": text
    }

    supabase.table("trial_evidence").insert(row).execute()

    return True


def build_queries(trial):
    nct_id = trial.get("nct_id") or ""
    title = trial.get("title") or ""
    sponsor = trial.get("sponsor") or ""
    intervention = trial.get("intervention_names") or ""
    primary_outcome = trial.get("primary_outcome") or ""

    queries = [
        f'"{nct_id}"',
        f'"{nct_id}" rheumatoid arthritis',
        f'"{title}"',
        f'"{intervention}" rheumatoid arthritis trial',
        f'"{intervention}" rheumatoid arthritis primary endpoint',
        f'"{sponsor}" "{intervention}" rheumatoid arthritis',
        f'"{primary_outcome}" rheumatoid arthritis "{intervention}"',
    ]

    # Remove empty or useless queries
    clean_queries = []

    for q in queries:
        q = q.strip()

        if len(q.replace('"', '').strip()) > 3:
            clean_queries.append(q)

    return clean_queries


def main():
    trials = get_all_ra_v1_trials()

    print("Total RA V1 trials to search:", len(trials))

    total_saved = 0
    total_no_results = 0

    for i, trial in enumerate(trials, start=1):
        nct_id = trial.get("nct_id")

        print("\n==============================")
        print(f"{i}/{len(trials)} Searching:", nct_id)

        queries = build_queries(trial)

        found_any = False

        for query in queries:
            print("Query:", query)

            pmids = search_pubmed(query, max_results=5)

            # Be polite to NCBI
            time.sleep(0.35)

            if not pmids:
                continue

            print("PMIDs found:", pmids)

            for pmid in pmids:
                article_text = fetch_pubmed_article(pmid)

                time.sleep(0.35)

                if article_text:
                    saved = save_evidence(nct_id, pmid, article_text)

                    if saved:
                        total_saved += 1
                        found_any = True
                        print("Saved PubMed evidence:", nct_id, pmid)

            # If exact NCT query worked, no need to keep searching weaker queries
            if found_any:
                break

        if not found_any:
            total_no_results += 1
            print("No PubMed evidence found:", nct_id)

    print("\nDone.")
    print("Total PubMed evidence rows saved:", total_saved)
    print("Trials with no PubMed evidence found:", total_no_results)


if __name__ == "__main__":
    main()