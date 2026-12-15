#!/usr/bin/env python3
"""
Automates downloading .mp3 files from six AAPCAppE text searches using
a CSV of transcripts and recording/speaker IDs.

Usage:
    python download_mp3s.py

Requires:
    python install requests pandas
"""

import os
import time
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 1. Configuration
CSV_FILE = "speaker_output.csv" 
OUTPUT_DIR = "speaker_mp3s"  # Folder to save downloaded .mp3 files

# URL sample 1: https://www.aapcappe.org/mp3/ALC-004-1/83/
# URL sample 2: https://www.aapcappe.org/mp3/AOHP-SJ-1/117/

REC_ID_COL = "recording"       # Column containing values like "ALC-004-1"
SPEAKER_COL = "speaker"        # Column containing values like "83"

COOKIE_STRING = "sessionid=jtoy8ne3f9nzg03u3zb5oa6q1bjrzwgn; csrftoken=mmZy01nz1Xb507LdjgmMHuQ0EaZxIEdow2876tEwaYDZ9GuSLMg7kmdgI9mhurOj"

URL_TEMPLATE = "https://www.aapcappe.org/mp3/{rec_id}/{spk_id}/"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://www.aapcappe.org/",
    "Cookie": COOKIE_STRING
}

# (connect timeout, read timeout) in seconds
TIMEOUT = (10, 60)
DELAY_SECONDS = 0.5  # Delay between requests to avoid rate limiting

# 2. Session that retries timeouts and server errors, waiting longer each time
session = requests.Session()
session.headers.update(HEADERS)
retries = Retry(
    total=5,
    backoff_factor=2,  # waits about 2, 4, 8, 16 s between retries
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
)
session.mount("https://", HTTPAdapter(max_retries=retries))

# 3. Setup output folder and load CSV
os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_csv(CSV_FILE)
total = len(df)

# 4. Loop through rows and download each audio file
for index, row in df.iterrows():    
    # Example: splits "AOHP-SJ-1.117:" into ("AOHP-SJ-1", "117")
    # or "ALC-004-1.83:" into ("ALC-004-1", "83")
    clean_val = str(row[REC_ID_COL]).strip().rstrip(":")
    rec_id, spk_id = clean_val.rsplit(".", 1)
    
    url = URL_TEMPLATE.format(rec_id=rec_id, spk_id=spk_id)
    filename = f"{rec_id}_{spk_id}.mp3"
    filepath = os.path.join(OUTPUT_DIR, filename)
    temp_path = filepath + ".part"

    # Skip if file already exists and is non-empty
    if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
        continue

    try:
        with session.get(url, timeout=TIMEOUT, stream=True) as response:
            content_type = response.headers.get("Content-Type", "")

            # Verify the response is audio and not the HTML login page
            if response.status_code == 200 and "text/html" not in content_type:
                # Write to a .part file first, then rename, so an interrupted
                # download never leaves a half-written .mp3 behind
                with open(temp_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        f.write(chunk)
                os.replace(temp_path, filepath)
                print(f"[{index + 1}/{total}] Saved: {filename} ({content_type})")
            else:
                print(f"[{index + 1}/{total}] Failed ({response.status_code}, {content_type}) -> {url}")

    except requests.RequestException as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        print(f"[{index + 1}/{total}] Error for {url}: {e}")

    time.sleep(DELAY_SECONDS)

print("Finished downloading!")