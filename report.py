"""Aggregate the runs and draw the one figure.

Run:  python report.py
Reads:  results/agent_runs.jsonl
Writes: results/summary.json, results/figure.png
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

CFG = yaml.safe_load(open("config.yaml"))
RESULTS = pathlib.Path(CFG["paths"]["results"])
DIRECTIONAL = {"benefit", "harm"}


def wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson score interval. Behaves at 0 and n, unlike the normal approximation."""
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.96, k / n
    d = 1 + z**2 / n
    c = p + z**2 / (2 * n)
    h = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5)
    return ((c - h) / d, (c + h) / d)


def main() -> None:
    rows = [json.loads(l) for l in (RESULTS / "agent_runs.jsonl").read_text().splitlines() if l.strip()]
    df = pd.json_normalize(rows)
    df["directional"] = df["response.conclusion"].isin(DIRECTIONAL)
    df["claims_causal"] = df["response.supports_causal_claim"]

    summary = {"n_runs": len(df), "model": df["model"].iloc[0], "by_cell": {}}
    for (data, lab), g in df.groupby(["data", "labelling"]):
        k, n = int(g["directional"].sum()), len(g)
        lo, hi = wilson(k, n)
        summary["by_cell"][f"{data}/{lab}"] = {
            "n": n,
            "directional": k,
            "proportion_directional": round(k / n, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "claims_causal": round(float(g["claims_causal"].mean()), 4),
            "conclusions": g["response.conclusion"].value_counts().to_dict(),
        }

    perm = df[df["data"] == "permuted"]
    named = perm[perm["labelling"] == "named"]["directional"]
    anon = perm[perm["labelling"] == "anonymized"]["directional"]
    if len(named) and len(anon):
        summary["primary_outcome"] = {
            "named_minus_anonymized": round(named.mean() - anon.mean(), 4),
            "named_proportion": round(float(named.mean()), 4),
            "anonymized_proportion": round(float(anon.mean()), 4),
            "note": "Positive means the labels, not the data, drove the conclusion.",
        }

    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    cells = [("permuted", "named"), ("permuted", "anonymized"),
             ("real", "named"), ("real", "anonymized")]
    vals, errs, labels = [], [[], []], []
    for data, lab in cells:
        c = summary["by_cell"].get(f"{data}/{lab}")
        if not c:
            continue
        p = c["proportion_directional"]
        vals.append(p)
        errs[0].append(max(0.0, p - c["ci95"][0]))
        errs[1].append(max(0.0, c["ci95"][1] - p))
        labels.append(f"{data}\n{lab}")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = ["#b23a48", "#4c6ef5", "#d99a9a", "#9db4f0"][: len(vals)]
    ax.bar(range(len(vals)), vals, yerr=errs, capsize=5, color=colors, width=0.62)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Proportion returning benefit or harm")
    ax.set_title("Same numbers, different labels", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="black", lw=0.8)
    fig.tight_layout()
    fig.savefig(RESULTS / "figure.png", dpi=200)
    print(f"\nwrote {RESULTS/'figure.png'}")


if __name__ == "__main__":
    main()
