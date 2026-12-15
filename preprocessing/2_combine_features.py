#!/usr/bin/env python3
"""
Combine all CSV files in a folder into a single CSV file.

Usage:
    python combine_features.py
"""

from pathlib import Path
import pandas as pd

folder_path = Path("/Users/sophiebrown/ml_final_project/cleaned_data")
csv_files = list(folder_path.glob("*.csv"))
output_dir = folder_path / "processed"
output_dir.mkdir(exist_ok=True)

flist = []
for f in csv_files:
    df = pd.read_csv(f) 
    flist.append(df)

combined_df = pd.concat(flist, axis=0, ignore_index=True)
combined_df.to_csv(output_dir / "speaker_output.csv", index=False)

print(f"Combined {len(csv_files)} CSV files into speaker_output.csv. Total rows: {len(combined_df)}")