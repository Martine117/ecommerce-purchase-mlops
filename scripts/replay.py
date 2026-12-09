"""Send rows of a CSV to the API, one request per row.

    python scripts/replay.py --file data/prepared/v2/train.csv --shuffle      normal traffic
    python scripts/replay.py --file data/drift/v3_evaluation.csv              drifted traffic
    python scripts/replay.py --file data/prepared/v2/train.csv --broken       requests that fail with 500
                                                                              (needs ENABLE_FAULT_INJECTION=true)
"""

import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter

import pandas as pd

FEATURES = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]

parser = argparse.ArgumentParser()
parser.add_argument("--file", required=True)
parser.add_argument("--url", default="http://localhost:8000/predict")
parser.add_argument("--rate", type=float, default=20, help="requests per second")
parser.add_argument("--limit", type=int, default=1000, help="number of rows to send")
parser.add_argument("--shuffle", action="store_true", help="send the rows in random order")
parser.add_argument("--broken", action="store_true", help="ask the API to fail (X-Fail header)")
args = parser.parse_args()

rows = pd.read_csv(args.file)[FEATURES]
if args.shuffle:
    rows = rows.sample(frac=1)
rows = rows.head(args.limit)

statuses = Counter()
for row in rows.to_dict(orient="records"):
    headers = {"Content-Type": "application/json", "X-Request-ID": uuid.uuid4().hex[:12]}
    if args.broken:
        headers["X-Fail"] = "1"
    body = json.dumps(row, default=lambda value: value.item()).encode()
    request = urllib.request.Request(args.url, data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            statuses[response.status] += 1
    except urllib.error.HTTPError as error:
        statuses[error.code] += 1
    except urllib.error.URLError:
        statuses["unreachable"] += 1
    time.sleep(1 / args.rate)

print("Responses by status:", dict(statuses))
