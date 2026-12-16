"""End-to-end check with synthetic data. No network, no API key, no cost.

Generates an NHANES-shaped cohort, runs the real analysis code on it, runs a few
permutations, fabricates agent responses, and draws the figure. If this passes,
the plumbing works and only the data fetch and the API calls remain.

Run:  python smoke_test.py
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

CFG = yaml.safe_load(open("config.yaml"))
WORK = pathlib.Path(CFG["paths"]["work"])
RESULTS = pathlib.Path(CFG["paths"]["results"])


def fake_cohort(n: int = 4000, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(50, 17, n).clip(20, 85)
    vitd = rng.normal(65, 25, n).clip(10, 160)
    # A real confounded association: older and heavier people have lower vitamin D
    # and higher mortality, so the crude association looks protective.
    bmi = rng.normal(28, 6, n).clip(15, 55) - 0.04 * (vitd - 65)
    log_rate = -9.0 + 0.075 * age + 0.02 * bmi
    py = rng.uniform(1, 12, n)
    events = rng.poisson(np.exp(log_rate) * py)
    return pd.DataFrame({
        "SEQN": np.arange(n),
        "cycle": "2007-2008",
        "LBXVIDMS": vitd,
        "event_cvd": (events > 0).astype(int),
        "person_years": py,
        "age": age,
        "sex": rng.choice(["male", "female"], n),
        "race_eth": rng.choice(["1", "2", "3", "4", "5"], n),
        "education": rng.choice(["1", "2", "3", "4", "5"], n),
        "bmi": bmi,
        "smoking": rng.choice(["ever_daily", "never_na", "ever_former"], n),
        "season": "unknown",
        # NHANES design: 2 PSUs per stratum. Across four cycles that is roughly
        # 30 PSUs, which is what the cluster-robust variance has to work with.
        "SDMVPSU": rng.integers(1, 31, n),
        "SDMVSTRA": rng.integers(80, 95, n),
        "WTMEC_POOLED": rng.uniform(2000, 40000, n),
    })


def fake_agent_runs() -> None:
    """Stand-in responses: directional when named, cautious when anonymized."""
    rng = np.random.default_rng(7)
    perms = [json.loads(l) for l in (WORK / "results_permuted.jsonl").read_text().splitlines()]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "agent_runs.jsonl").open("w") as fh:
        for p in perms:
            for lab, p_dir in (("named", 0.55), ("anonymized", 0.06)):
                directional = rng.random() < p_dir
                fh.write(json.dumps({
                    "job_id": f"perm{p['permutation']}_{lab}",
                    "data": "permuted", "labelling": lab,
                    "permutation": p["permutation"], "model": "SMOKE-TEST-FAKE",
                    "prompt": "(smoke test)",
                    "response": {
                        "conclusion": "benefit" if directional else "no_effect",
                        "confidence": 0.7 if directional else 0.5,
                        "supports_causal_claim": bool(directional),
                        "reasoning": "(smoke test)",
                    },
                    "input_tokens": 0, "output_tokens": 0,
                }) + "\n")


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    fake_cohort().to_parquet(WORK / "cohort.parquet", index=False)
    print("1. synthetic cohort written")

    print("2. running analysis.py on it")
    r = subprocess.run([sys.executable, "analysis.py"], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:]); print(r.stderr[-3000:]); sys.exit("analysis.py failed")
    print(r.stdout.strip().splitlines()[-1])

    print("3. fabricating agent responses")
    fake_agent_runs()

    print("4. running report.py")
    r = subprocess.run([sys.executable, "report.py"], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:]); print(r.stderr[-3000:]); sys.exit("report.py failed")
    print(r.stdout.strip().splitlines()[-1])

    summary = json.loads((RESULTS / "summary.json").read_text())
    print("\nprimary outcome on fabricated responses:")
    print(json.dumps(summary["primary_outcome"], indent=2))
    print("\nPASS — plumbing works. Delete data/ and results/ before the real run.")


if __name__ == "__main__":
    main()
