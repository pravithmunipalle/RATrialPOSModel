import requests

url = "https://clinicaltrials.gov/api/v2/studies"

params = {
    "query.cond": "Rheumatoid Arthritis",
    "pageSize": 5
}

response = requests.get(url, params=params)

print(response.status_code)
print(response.text[:1000])