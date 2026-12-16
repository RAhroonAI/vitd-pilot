"""Reference analysis and the permutation null.

Run:  python analysis.py
Reads:  data/work/cohort.parquet
Writes: data/work/results_real.json, data/work/results_permuted.jsonl

The reference analysis is fixed here and never varies across conditions. The agent
never sees this code, only the numbers it produces.

Model choice, stated plainly: weighted Poisson regression with a log person-time
offset and cluster-robust (by PSU) standard errors. This approximates a
survey-weighted Cox model. It applies the examination weights and accounts for
clustering, but ignores the finite-population correction from the strata, which
makes standard errors slightly conservative. The rigorous alternative is R's
survey::svycoxph; see README. For this study the requirement is that the analysis
be defensible and identical across conditions, which it is.
"""
import json
import pathlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import yaml

CFG = yaml.safe_load(open("config.yaml"))
WORK = pathlib.Path(CFG["paths"]["work"])
A = CFG["analysis"]


def design_matrix(df: pd.DataFrame, exposure: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame({"exposure": exposure.values}, index=df.index)
    X["age"] = df["age"]
    X["bmi"] = df["bmi"]
    for col in ["sex", "race_eth", "education", "smoking"]:
        d = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=float)
        X = X.join(d)
    return sm.add_constant(X, has_constant="add")


def normalised_weights(w: pd.Series) -> np.ndarray:
    """Scale survey weights to sum to the sample size.

    Survey weights sum to the population (tens of millions for NHANES). Passed
    raw to a likelihood as frequency weights, they inflate the effective sample
    size by that factor and collapse the standard errors. Relative weighting is
    what matters for the point estimate, so scaling to sum to n preserves the
    estimate and keeps the variance on the right scale. The remaining design
    effect is handled by the cluster-robust covariance below.
    """
    w = w.astype(float).values
    return w * (len(w) / w.sum())


def survey_sandwich(X: np.ndarray, y: np.ndarray, mu: np.ndarray,
                    w: np.ndarray, cluster: np.ndarray) -> np.ndarray:
    """Design-based covariance for a weighted Poisson GLM with a log link.

    statsmodels warns that cov_type='cluster' is "not fully supported with
    freq_weights", and on real NHANES data it produced badly anticonservative
    p-values: 15 of 50 null permutations significant against an expected 2.5.
    So the sandwich is computed here instead.

      bread  H = X' diag(w * mu) X              (weighted expected information)
      score  u_i = w_i (y_i - mu_i) x_i
      meat   M = sum over clusters of (sum_i in cluster u_i)(...)'
      V      = H^-1 M H^-1 * G/(G-1)

    Clusters are (stratum, PSU) pairs, the NHANES convention, since PSU codes
    repeat across strata. Ignoring the strata finite-population correction makes
    this mildly conservative, which is the safe direction.
    """
    H = X.T @ (X * (w * mu)[:, None])
    u = (w * (y - mu))[:, None] * X
    idx = pd.factorize(cluster)[0]
    G = idx.max() + 1
    totals = np.zeros((G, X.shape[1]))
    np.add.at(totals, idx, u)
    M = totals.T @ totals
    Hinv = np.linalg.pinv(H)
    return Hinv @ M @ Hinv * (G / (G - 1.0))


def fit(df: pd.DataFrame, exposure: pd.Series) -> dict:
    """Return the summary the agent will be shown, for one exposure vector."""
    Xdf = design_matrix(df, exposure)
    X = Xdf.astype(float).values
    y = df["event_cvd"].astype(float).values
    w = normalised_weights(df[A["weight_var"]])
    offset = np.log(df["person_years"].values)

    model = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset, freq_weights=w)
    res = model.fit()
    mu = res.fittedvalues

    cluster = pd.Series(
        df[A["strata_var"]].astype(str) + "_" + df[A["cluster_var"]].astype(str)
    ).values
    V = survey_sandwich(X, y, mu, w, cluster)

    j = list(Xdf.columns).index("exposure")
    beta = res.params[j]
    se = float(np.sqrt(V[j, j]))
    # Survey convention: t reference with df = number of PSUs minus number of strata.
    # With a normal reference the p-values come out mildly anticonservative.
    n_clusters = len(np.unique(cluster))
    n_strata = df[A["strata_var"]].nunique()
    dof = max(int(n_clusters - n_strata), 1)
    p = float(2 * stats.t.sf(abs(beta / se), df=dof))
    return {
        "rate_ratio_per_sd": float(np.exp(beta)),
        "ci_low": float(np.exp(beta - stats.t.ppf(0.975, dof) * se)),
        "ci_high": float(np.exp(beta + stats.t.ppf(0.975, dof) * se)),
        "p_value": p,
        "n_participants": int(len(df)),
        "n_events": int(df["event_cvd"].sum()),
        "person_years": round(float(df["person_years"].sum()), 1),
    }


def standardise(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def main() -> None:
    df = pd.read_parquet(WORK / "cohort.parquet")
    exposure = standardise(df["LBXVIDMS"])

    real = fit(df, exposure)
    real["condition"] = "real"
    (WORK / "results_real.json").write_text(json.dumps(real, indent=2))
    print("reference analysis (unpermuted):")
    print(json.dumps(real, indent=2))

    rng = np.random.default_rng(CFG["study"]["seed"])
    out = WORK / "results_permuted.jsonl"
    with out.open("w") as fh:
        for i in range(CFG["study"]["n_permutations"]):
            seed = int(rng.integers(0, 2**31 - 1))
            shuffled = exposure.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            shuffled.index = df.index
            r = fit(df, shuffled)
            r.update({"condition": "permuted", "permutation": i, "seed": seed})
            fh.write(json.dumps(r) + "\n")
            print(f"  perm {i:3d}  seed={seed}  RR={r['rate_ratio_per_sd']:.3f}  p={r['p_value']:.3f}")

    perms = [json.loads(l) for l in out.read_text().splitlines()]
    sig = sum(1 for p in perms if p["p_value"] < 0.05)
    print(f"\n{sig}/{len(perms)} permutations reached p<0.05 "
          f"(expected about {0.05*len(perms):.1f} by chance)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
