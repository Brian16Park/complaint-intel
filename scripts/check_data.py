"""Check the data files are in place and intact."""
import hashlib
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RAW_ZIP = REPO / "data" / "raw" / "CCDB_Export_4_November_2022_through_August_2023.zip"
ANSWER_KEY = REPO / "data" / "answer_key" / "dataset_v1.parquet"

# The raw zip: what's inside, and is every byte intact?
with zipfile.ZipFile(RAW_ZIP) as z:
    for info in z.infolist():
        print(f"inside the zip: {info.filename}  ({info.file_size / 1e9:.2f} GB unzipped)")
    broken = z.testzip()   # re-reads everything in the zip and checks it; None means nothing is damaged
print("zip intact:", broken is None)

# A fingerprint of this exact file. Any change to even one byte gives a completely different one.
with open(RAW_ZIP, "rb") as f:
    print("SHA-256:", hashlib.file_digest(f, "sha256").hexdigest())

# The answer key from Colab: does it have last time's numbers?
old = pd.read_parquet(ANSWER_KEY)
print(f"\nanswer key: {len(old):,} rows x {old.shape[1]} columns (last time: 230,936 x 18)")
print("rows per split (last time: train 184,748 / val 23,094 / test 23,094):")
print(old["split"].value_counts().to_string())