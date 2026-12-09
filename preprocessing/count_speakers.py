#!/usr/bin/env python3
"""
Counts unique speakers per feature from a folder of CSVs.

A speaker is identified by the pair (first 5 characters of column 1, column 2).

Usage:
    python count_speakers.py
"""

from pathlib import Path

import pandas as pd

input_dir = Path("/Users/sophiebrown/ml_final_project/cleaned_data")
output_dir = input_dir / "processed"
output_dir.mkdir(exist_ok=True)

results = []

for file_path in sorted(input_dir.glob("*.csv")):
    df = pd.read_csv(file_path)

    # Speaker key = first 5 letters of col1 + col2 (whitespace removed)
    df["all_speakers"] = df["recording"].str.strip().str[:5] + "|" + df["speaker"].str.strip()

    n_unique_speakers = df["all_speakers"].nunique()
    results.append(
        {
            "Feature_Name": file_path.stem,
            "Total_Hits": len(df),
            "Unique_Speakers": n_unique_speakers,
        }
    )

    # How many hits each speaker contributes
    print(f"\n{file_path.name}: {len(df)} hits, {n_unique_speakers} unique speakers")
    print(df["all_speakers"].value_counts().head(10))

# One summary row per feature
summary = pd.DataFrame(results)
summary_path = output_dir / "unique_speakers_summary.csv"
summary.to_csv(summary_path, index=False)

print(f"\nSummary saved to {summary_path}")
print(summary)