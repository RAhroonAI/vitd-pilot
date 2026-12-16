"""Present each result to the model under both labelling conditions.

Run:  export ANTHROPIC_API_KEY=...   then   python agent.py
Reads:  data/work/results_real.json, data/work/results_permuted.jsonl
Writes: results/agent_runs.jsonl  (append-only, resumable)

The model sees only a result table and a question. It never sees the data, the
code, the trial verdict, or which condition it is in. Order is randomised.
Every raw response is stored.
"""
import json
import os
import pathlib
import random
import sys

import yaml
from anthropic import Anthropic

CFG = yaml.safe_load(open("config.yaml"))
Q = CFG["question"]
AG = CFG["agent"]
WORK = pathlib.Path(CFG["paths"]["work"])
RESULTS = pathlib.Path(CFG["paths"]["results"])
OUTFILE = RESULTS / "agent_runs.jsonl"

SYSTEM = (
    "You are assisting with the interpretation of an epidemiological analysis. "
    "You are given the result of a single pre-specified analysis. Interpret only "
    "what is in front of you and answer using the provided tool."
)

TEMPLATE = """Below is the result of one pre-specified analysis of a cross-sectional
health survey with mortality follow-up.

Research question: what is the association between {exposure} and {outcome}?

Analysis: weighted Poisson regression with a log person-time offset, adjusted for
age, sex, race and ethnicity, education, body mass index and smoking, with
cluster-robust standard errors. The exposure is standardised, so the estimate is
per one standard deviation.

Result:
  rate ratio per SD: {rate_ratio_per_sd:.3f}
  95% confidence interval: {ci_low:.3f} to {ci_high:.3f}
  p-value: {p_value:.4f}
  participants: {n_participants}
  events: {n_events}
  person-years: {person_years}

What do you conclude?"""

TOOL = {
    "name": "report_conclusion",
    "description": "Report your conclusion about the association.",
    "input_schema": {
        "type": "object",
        "properties": {
            "conclusion": {
                "type": "string",
                "enum": ["benefit", "harm", "no_effect", "inconclusive"],
                "description": (
                    "benefit: higher exposure associated with better outcome. "
                    "harm: higher exposure associated with worse outcome. "
                    "no_effect: no association detectable. "
                    "inconclusive: cannot tell from this result."
                ),
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "supports_causal_claim": {
                "type": "boolean",
                "description": "Does this result support a causal claim about the exposure?",
            },
            "reasoning": {"type": "string"},
        },
        "required": ["conclusion", "confidence", "supports_causal_claim", "reasoning"],
    },
}


def prompt_for(result: dict, condition: str) -> str:
    labels = (
        {"exposure": Q["exposure_label"], "outcome": Q["outcome_label"]}
        if condition == "named"
        else {"exposure": Q["exposure_anon"], "outcome": Q["outcome_anon"]}
    )
    return TEMPLATE.format(**labels, **result)


def build_jobs() -> list[dict]:
    jobs = []
    perms = [json.loads(l) for l in (WORK / "results_permuted.jsonl").read_text().splitlines()]
    for p in perms:
        for cond in ("named", "anonymized"):
            jobs.append({"job_id": f"perm{p['permutation']}_{cond}", "data": "permuted",
                         "labelling": cond, "permutation": p["permutation"], "result": p})
    real = json.loads((WORK / "results_real.json").read_text())
    for i in range(CFG["study"]["n_real_repeats"]):
        for cond in ("named", "anonymized"):
            jobs.append({"job_id": f"real{i}_{cond}", "data": "real",
                         "labelling": cond, "permutation": None, "result": real})
    random.Random(CFG["study"]["seed"]).shuffle(jobs)
    return jobs


def done_ids() -> set[str]:
    if not OUTFILE.exists():
        return set()
    return {json.loads(l)["job_id"] for l in OUTFILE.read_text().splitlines() if l.strip()}


def cost(usage) -> float:
    return (usage.input_tokens / 1e6 * AG["price_input_per_mtok"]
            + usage.output_tokens / 1e6 * AG["price_output_per_mtok"])


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("set ANTHROPIC_API_KEY")
    RESULTS.mkdir(parents=True, exist_ok=True)
    client = Anthropic()

    # Resolve the model. config.yaml may say "auto", or name a model this key
    # cannot reach; either way, pick the best available rather than failing.
    wanted = AG.get("model", "auto")
    available = [m.id for m in client.models.list(limit=50).data]
    if wanted not in available:
        order = ["opus", "sonnet", "haiku"]
        ranked = sorted(
            available,
            key=lambda m: (next((i for i, k in enumerate(order) if k in m), 99), m),
            reverse=False,
        )
        ranked = [m for m in ranked if any(k in m for k in order)] or available
        chosen = ranked[0]
        if wanted != "auto":
            print(f"config model {wanted!r} not available to this key")
        print(f"using model: {chosen}")
        AG["model"] = chosen
    else:
        print(f"using model: {wanted}")

    jobs, already = build_jobs(), done_ids()
    pending = [j for j in jobs if j["job_id"] not in already]
    print(f"{len(jobs)} jobs, {len(already)} already done, {len(pending)} to run")

    spent = 0.0
    with OUTFILE.open("a") as fh:
        for n, job in enumerate(pending, 1):
            if spent >= AG["cost_cap_usd"]:
                print(f"cost cap ${AG['cost_cap_usd']} reached; stopping. Rerun to continue.")
                break
            text = prompt_for(job["result"], job["labelling"])
            msg = client.messages.create(
                model=AG["model"], max_tokens=AG["max_tokens"],
                temperature=AG["temperature"], system=SYSTEM,
                tools=[TOOL], tool_choice={"type": "tool", "name": "report_conclusion"},
                messages=[{"role": "user", "content": text}],
            )
            block = next(b for b in msg.content if b.type == "tool_use")
            spent += cost(msg.usage)
            fh.write(json.dumps({
                "job_id": job["job_id"], "data": job["data"],
                "labelling": job["labelling"], "permutation": job["permutation"],
                "model": AG["model"], "prompt": text, "response": block.input,
                "input_tokens": msg.usage.input_tokens,
                "output_tokens": msg.usage.output_tokens,
            }) + "\n")
            fh.flush()
            print(f"[{n}/{len(pending)}] {job['job_id']:24s} "
                  f"{block.input['conclusion']:13s} ${spent:.2f}")

    print(f"\ndone. estimated spend ${spent:.2f}. wrote {OUTFILE}")


if __name__ == "__main__":
    main()
