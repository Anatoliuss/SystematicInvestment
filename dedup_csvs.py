"""Quick script to remove duplicate rows from all existing hourly CSVs."""
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data_wrds")

for fname in sorted(os.listdir(DATA_DIR)):
    if not fname.endswith("_hourly.csv"):
        continue
    path = os.path.join(DATA_DIR, fname)
    df = pd.read_csv(path)
    before = len(df)
    df = df.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    after = len(df)
    if before != after:
        df.to_csv(path, index=False)
        print(f"{fname}: {before} -> {after} rows (removed {before - after} duplicates)")
    else:
        print(f"{fname}: {after} rows (no duplicates)")

print("\nDone!")
