#!/usr/bin/env python3
"""
Drops duplicates from neg_concord.csv and saves the result to a new CSV file.

Usage:
    python dedupe.py
"""

import pandas as pd

# 1. Load the CSV file
df = pd.read_csv('neg_concord.csv')

# 2. Remove exact duplicate rows (keeps the first occurrence)
df_cleaned = df.drop_duplicates(subset=["gold_transcript"], keep='first')
# duplicates = df[df.duplicated(keep=False)]

# 3. Save the cleaned data to a new CSV
df_cleaned.to_csv('deduped_neg_concord.csv', index=False)

print(f"Removed {len(df) - len(df_cleaned)} duplicates.")