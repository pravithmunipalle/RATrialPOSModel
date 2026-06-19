import os
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

response = (
    supabase
    .table("ra_v1_trials")
    .select("*")
    .not_.is_("label", "null")
    .execute()
)

df = pd.DataFrame(response.data)

cols = [
    "nct_id",
    "title",
    "phase",
    "status",
    "sponsor",
    "enrollment",
    "population_segment",
    "endpoint_intent",
    "comparator_type",
    "primary_completion_date",
    "label",
]

df = df[cols]

df.to_csv("ra_training_dataset.csv", index=False)

print("Exported ra_training_dataset.csv")
print("Rows:", len(df))
print(df["label"].value_counts())