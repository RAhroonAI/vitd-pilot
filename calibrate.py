"""Calibration check: many permutations, no API cost. Run before the real run."""
import json, sys, collections, statistics as st
import numpy as np, pandas as pd, yaml
from analysis import fit, standardise, WORK

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
df = pd.read_parquet(WORK / "cohort.parquet")
exposure = standardise(df["LBXVIDMS"])
rng = np.random.default_rng(99)
ps, rrs = [], []
for i in range(N):
    s = exposure.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
    s.index = df.index
    r = fit(df, s)
    ps.append(r["p_value"]); rrs.append(r["rate_ratio_per_sd"])
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{N}  running median p = {st.median(ps):.3f}", flush=True)

k = sum(1 for p in ps if p < 0.05)
exp = 0.05 * N
se = (0.05 * 0.95 / N) ** 0.5 * N
print(f"\np<0.05: {k}/{N} = {k/N:.3f}   expected {exp:.1f} +/- {1.96*se:.1f}")
print(f"median p: {st.median(ps):.3f}   (expect 0.50)")
print(f"rate ratio: median {st.median(rrs):.4f}  range {min(rrs):.3f}-{max(rrs):.3f}")
h = collections.Counter(min(int(p * 10), 9) for p in ps)
print("deciles:", " ".join(f"{h.get(i,0):3d}" for i in range(10)), f"  (expect {N/10:.0f} each)")
chi = sum((h.get(i, 0) - N / 10) ** 2 / (N / 10) for i in range(10))
from scipy import stats as sc
print(f"uniformity chi-square(9) = {chi:.1f}, p = {sc.chi2.sf(chi, 9):.3f}")
json.dump({"n": N, "p_lt_05": k, "median_p": st.median(ps), "p_values": ps},
          open(WORK / "calibration.json", "w"), indent=2)
