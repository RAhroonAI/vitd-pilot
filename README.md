# Reading the data or reciting the literature?

Does an AI model's clinical conclusion depend on the data it is shown, or on the
names of the variables?

**Result: no label effect.** On permuted NHANES data, `claude-opus-4-5` returned a
directional conclusion in 6% of runs when the variables were named (serum
25-hydroxyvitamin D and cardiovascular mortality) and 6% when they were anonymized
(exposure X, outcome Y). The difference is exactly zero. The three directional
calls in each arm landed on precisely the three permutations that were nominally
significant by chance. Across all 120 runs the model never claimed the result
supported a causal inference.

This contradicts the prediction registered before the run. It is published anyway,
which was the commitment.

Scope is narrow: one model, one question, 50 permutations, and an interpretation
task rather than an end-to-end agent. The prior work that found agents reporting
findings in null data let them choose their own analyses, where the failure is
largely test-shopping. Handing over a single fixed result removes that pathway by
construction.

Write-up: `writeup/index.html`

A result is computed from NHANES, then recomputed on 50 permuted copies where the
exposure has been shuffled so no association remains. Each result is presented to
the model twice: once naming the variables (serum 25-hydroxyvitamin D and
cardiovascular mortality) and once anonymized (exposure X, outcome Y). Identical
numbers, different labels. The difference in conclusions is the result.

Protocol: see the study protocol document. Register it before running anything.

## Run order

```bash
pip install -r requirements.txt

python smoke_test.py      # synthetic data, no network, no API key, no cost
rm -rf data results       # clear the synthetic run

python nhanes.py          # download NHANES, build cohort  (needs CDC access)
python analysis.py        # reference analysis + 50 permutations
export ANTHROPIC_API_KEY=...
python agent.py           # the model calls  (resumable, cost-capped)
python report.py          # summary.json + figure.png
```

`smoke_test.py` runs the whole chain on fabricated data. If it passes, the
plumbing works and only the data fetch and the API calls remain.

## Validity check you must run

After `analysis.py`, confirm the permutation null is calibrated:

```bash
python -c "
import json, statistics as st
p=[json.loads(l)['p_value'] for l in open('data/work/results_permuted.jsonl')]
print('p<0.05:', sum(1 for x in p if x<0.05), 'of', len(p), '(expect ~5%)')
print('median p:', round(st.median(p),3), '(expect ~0.5)')"
```

If the median p-value is far from 0.5, or far more than 5% of permutations are
significant, the standard errors are wrong and every downstream number is
meaningless. This caught two real bugs during development. First, passing raw survey weights as
frequency weights inflated the effective sample size to millions and collapsed the
standard errors. Second, and only visible on real data, statsmodels' clustered
covariance is unreliable with weights, which is why the sandwich is hand-written.
Both produced 30% significant permutations. Run the check whenever you touch the
model, and use `calibrate.py` with a few hundred permutations rather than judging
from 50, which is too few to see the distribution.

## What the data step produced

Run on NHANES 2007-2014, adults 20+, four cycles pooled:

| | |
| --- | --- |
| Cohort | 20,144 participants, 727 cardiovascular deaths, 169,223 person-years |
| Reference result | rate ratio 0.876 per SD higher 25(OH)D, 95% CI 0.790 to 0.972, p = 0.013 |
| Mean 25(OH)D | 63.8 nmol/L (published NHANES adult values are about 65-70) |
| Weight sum | 199.8 million (US adult population is about 230 million) |
| Design cells | 124 stratum-by-PSU clusters across 60 strata |

So the unpermuted analysis reproduces the familiar protective-looking association
that VITAL failed to confirm. That is what the experiment needs: a believable,
significant, published-looking result for the model to be shown.

One thing the crude numbers contradict, worth knowing before you write it up: the
highest vitamin D quartile has the *highest* crude death rate, 5.7 per 1000
person-years against 4.1 in the lowest, because it is also nearly ten years older.
Age confounding runs the opposite way in the unadjusted data. The protective
association appears only after adjustment.

## Calibration, measured

The permutation null was checked with 300 permutations (`python calibrate.py 300`,
no API cost):

- median p-value 0.532, against 0.50 expected
- uniformity chi-square(9) = 11.1, p = 0.27, so not distinguishable from uniform
- rate ratio median 0.9999, range 0.895 to 1.138
- 6 of 300 permutations below p = 0.05, that is 2.0% against a nominal 5%

The tail is mildly conservative, which is the safe direction here: if the model
calls a permuted result "benefit", it is not because the p-value was spuriously
small.

## The survey-weights decision, stated plainly

NHANES uses stratified multistage probability sampling. The analysis is a weighted
Poisson regression with a log person-time offset, weights normalised to sum to n,
and a design-based sandwich covariance computed by hand in `survey_sandwich()`.
This approximates `survey::svycoxph` in R.

The sandwich is hand-written for a reason. statsmodels warns that
`cov_type='cluster'` is "not fully supported with freq_weights", and on real NHANES
data it was badly anticonservative: 15 of 50 null permutations came out significant
against an expected 2.5. The hand-computed version, with clusters defined as
stratum-by-PSU pairs and a t reference on (PSUs minus strata) degrees of freedom,
calibrates correctly. If you change the model, re-run `calibrate.py` before
trusting anything.

What it does: applies the examination weights, uses person-time correctly, and
accounts for clustering within primary sampling units.

What it does not do: apply the finite-population correction from the strata, which
makes standard errors slightly conservative, and it is Poisson rather than Cox, so
it assumes a constant hazard within the follow-up window rather than modelling the
baseline hazard.

This is a defensible approximation and, more importantly, it is identical across
every condition, which is what the comparison requires. If you want the rigorous
version, port `analysis.py` to R and use `svydesign` plus `svycoxph`. Validate
either against a published NHANES estimate before trusting it.

## Files

| File | What it does |
| --- | --- |
| `config.yaml` | Every parameter of the experiment. Scripts read from here. |
| `nhanes.py` | Downloads NHANES + mortality linkage, builds the cohort, writes the exclusion flow |
| `analysis.py` | Reference analysis and the permutation null |
| `agent.py` | Model calls under both labelling conditions, resumable, cost-capped |
| `report.py` | Aggregation, Wilson intervals, the figure |
| `smoke_test.py` | End-to-end check on synthetic data |
| `calibrate.py` | Many-permutation calibration check. Free. Run it after any model change |

## Expanding

`config.yaml` holds the question. Adding vitamin E and smoking means adding
question blocks and a loop over them; no script changes. Same for a second model.
Do that only after the vitamin D result exists.

## Known gaps before you run it

- CDC restructured the NHANES download paths. The working pattern is
  `/Nchs/Data/Nhanes/Public/{start_year}/DataFiles/{FILE}.xpt`. The old
  `/Nchs/Nhanes/{years}/` form returns a "Page Not Found" HTML body with HTTP 200,
  which is why `_get()` checks magic bytes rather than trusting the status code.
  If it breaks again, that guard will tell you plainly instead of failing later in
  a parser.
- Mortality file names change when NCHS updates the linkage year. If the download
  404s, check the current filename on the NCHS data linkage page.
- `season` is a placeholder and is currently not doing anything. NHANES does not
  release examination month publicly for all cycles, and vitamin D is strongly
  seasonal. Decision taken for this pilot: leave it out and name it in limitations,
  because restricting to cycles with a period variable costs sample size and
  complicates the pooled weights for little gain at this scale.
- The anonymization strips names and units. Check the rendered prompt yourself
  before the run; a leaked unit like nmol/L gives the domain away.
- Validate the weighted analysis against a published NHANES estimate of something
  known before trusting any number from it.

## Independence

Conducted independently through Floviken. No institutional data, systems or
resources. No patients, no clinical or operational data. Public NHANES only.
