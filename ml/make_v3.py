"""Build a deterministic, deliberately drifted evaluation file for monitoring tests only.

    python -m ml.make_v3

Shifts the arrival mix toward uncommon traffic sources and November sessions, as a holiday
campaign would. Written to data/drift/v3_evaluation.csv. Never used for training.
"""

from pathlib import Path

import pandas as pd

SEED = 468
SOURCE = Path("data/prepared/evaluation/test.csv")
TARGET = Path("data/drift/v3_evaluation.csv")


def main():
    test = pd.read_csv(SOURCE)
    uncommon_traffic = test[~test["TrafficType"].isin([1, 2, 3])]
    november = test[test["Month"] == "Nov"]
    drifted = pd.concat([
        uncommon_traffic.sample(400, replace=True, random_state=SEED),
        november.sample(400, replace=True, random_state=SEED),
        test.sample(68, random_state=SEED),
    ]).sample(frac=1, random_state=SEED)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    drifted.to_csv(TARGET, index=False, lineterminator="\n")
    print(f"Wrote {len(drifted)} drifted rows to {TARGET}")


if __name__ == "__main__":
    main()
