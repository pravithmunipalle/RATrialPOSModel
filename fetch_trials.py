import requests

url = "https://clinicaltrials.gov/api/v2/studies"

params = {
    "query.cond": "Rheumatoid Arthritis",
    "pageSize": 5
}

response = requests.get(url, params=params)

data = response.json()

for study in data["studies"]:

    ident = study["protocolSection"]["identificationModule"]

    status_mod = study["protocolSection"]["statusModule"]

    sponsor_mod = study["protocolSection"].get(
        "sponsorCollaboratorsModule", {}
    )

    print("NCT ID:", ident.get("nctId"))

    print("Title:", ident.get("briefTitle"))

    print("Status:", status_mod.get("overallStatus"))

    print(
        "Sponsor:",
        sponsor_mod.get("leadSponsor", {}).get("name")
    )

    print("--------------")