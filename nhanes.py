"""Fetch NHANES files and build the analysis cohort.

Run:  python nhanes.py
Writes: data/work/cohort.parquet  +  data/work/cohort_flow.json

Needs network access to wwwn.cdc.gov and ftp.cdc.gov.
"""
import json
import pathlib
import sys

import pandas as pd
import requests
import yaml

CFG = yaml.safe_load(open("config.yaml"))
RAW = pathlib.Path(CFG["paths"]["raw"])
WORK = pathlib.Path(CFG["paths"]["work"])

# Fixed-width layout of the NHANES public-use linked mortality file.
# Source: NCHS "Public-Use Linked Mortality File" documentation.
MORT_COLSPECS = [
    (0, 14), (14, 15), (15, 16), (16, 19), (19, 20),
    (20, 21), (21, 22), (22, 26), (26, 34), (34, 42), (42, 45), (45, 48),
]
MORT_NAMES = [
    "SEQN", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "DIABETES",
    "HYPERTEN", "DODQTR", "DODYEAR", "WGT_NEW", "SA_WGT_NEW",
    "PERMTH_INT", "PERMTH_EXM",
]
# UCOD_LEADING codes 001 (heart disease) and 005 (cerebrovascular) = cardiovascular death.
CVD_CODES = {"001", "005"}


def _get(url: str, dest: pathlib.Path, expect: str = "") -> pathlib.Path:
    """Download, refusing anything that is not the file type we asked for.

    CDC serves "Page Not Found" as an HTML body with HTTP 200, so raise_for_status
    is not enough: a 404 page will happily save as VID_E.XPT and fail later with a
    confusing parser error. XPORT files begin with "HEADER RECORD".
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"  fetching {url}")
    r = requests.get(url, timeout=180, headers={"User-Agent": "research-script"})
    r.raise_for_status()
    body = r.content
    if body[:200].lstrip().lower().startswith(b"<!doctype html") or b"<html" in body[:200].lower():
        raise RuntimeError(
            f"{url} returned an HTML page, not a data file. The CDC path has probably "
            f"changed again; check the current URL on the NHANES site and update "
            f"nhanes.base_url in config.yaml."
        )
    if expect == "xport" and not body.startswith(b"HEADER RECORD"):
        raise RuntimeError(f"{url} is not an XPORT file (starts with {body[:16]!r}).")
    dest.write_bytes(body)
    return dest


def fetch_cycle(tag: str, years: str, year: int) -> dict:
    base = CFG["nhanes"]["base_url"].format(years=years, year=year)
    out = {}
    for key, pattern in CFG["nhanes"]["files"].items():
        fname = pattern.format(tag=tag)
        out[key] = _get(base + fname, RAW / years / fname, expect="xport")
    mort_name = CFG["nhanes"]["mortality_file"].format(years=years.replace("-", "_"))
    out["mort"] = _get(CFG["nhanes"]["mortality_url"] + mort_name, RAW / years / mort_name)
    return out


def load_cycle(paths: dict, years: str) -> pd.DataFrame:
    vitd = pd.read_sas(paths["vitd"], format="xport")[["SEQN", "LBXVIDMS"]]
    demo = pd.read_sas(paths["demo"], format="xport")[
        ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2",
         "SDMVPSU", "SDMVSTRA", "WTMEC2YR", "RIDEXPRG"]
    ]
    bmx = pd.read_sas(paths["bmx"], format="xport")[["SEQN", "BMXBMI"]]
    smq = pd.read_sas(paths["smq"], format="xport")[["SEQN", "SMQ020", "SMQ040"]]

    # The mortality file writes missing values as ".", so every numeric column
    # arrives as text. Read it all as text, then coerce deliberately.
    mort = pd.read_fwf(
        paths["mort"], colspecs=MORT_COLSPECS, names=MORT_NAMES, dtype=str,
    )[["SEQN", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "PERMTH_EXM"]]
    for col in ["SEQN", "ELIGSTAT", "MORTSTAT", "PERMTH_EXM"]:
        mort[col] = pd.to_numeric(mort[col].str.strip(), errors="coerce")
    mort["UCOD_LEADING"] = mort["UCOD_LEADING"].str.strip()

    df = vitd.merge(demo, on="SEQN", how="inner")
    df = df.merge(bmx, on="SEQN", how="left")
    df = df.merge(smq, on="SEQN", how="left")
    df = df.merge(mort, on="SEQN", how="left")
    df["cycle"] = years
    return df


def build() -> None:
    frames, flow = [], {}
    for c in CFG["nhanes"]["cycles"]:
        print(f"[{c['years']}]")
        frames.append(load_cycle(fetch_cycle(c["tag"], c["years"], c["year"]), c["years"]))
    df = pd.concat(frames, ignore_index=True)
    flow["merged_participants"] = len(df)

    n_cycles = len(CFG["nhanes"]["cycles"])
    df["WTMEC_POOLED"] = df["WTMEC2YR"] / n_cycles  # NCHS pooling rule

    steps = [
        ("age >= %d" % CFG["cohort"]["min_age"], df["RIDAGEYR"] >= CFG["cohort"]["min_age"]),
        ("has serum 25(OH)D", df["LBXVIDMS"].notna()),
        ("mortality-eligible", df["ELIGSTAT"] == 1),
        ("mortality status known", df["MORTSTAT"].notna()),
        ("follow-up > 0 months", df["PERMTH_EXM"].fillna(0) > 0),
        ("not pregnant at exam", df["RIDEXPRG"] != 1),
        ("positive examination weight", df["WTMEC_POOLED"].fillna(0) > 0),
    ]
    for label, mask in steps:
        before = len(df)
        df = df[mask.reindex(df.index, fill_value=False)]
        flow[label] = {"kept": len(df), "dropped": before - len(df)}

    df["event_cvd"] = (
        (df["MORTSTAT"] == 1) & (df["UCOD_LEADING"].isin(CVD_CODES))
    ).astype(int)
    df["person_years"] = df["PERMTH_EXM"] / 12.0

    df["age"] = df["RIDAGEYR"]
    df["sex"] = df["RIAGENDR"].map({1: "male", 2: "female"})
    df["race_eth"] = df["RIDRETH1"].astype("Int64").astype(str)
    df["education"] = df["DMDEDUC2"].where(df["DMDEDUC2"].between(1, 5)).astype("Int64").astype(str)
    df["bmi"] = df["BMXBMI"]
    df["smoking"] = (
        df["SMQ020"].map({1: "ever", 2: "never"}).fillna("unknown")
        + "_" + df["SMQ040"].map({1: "daily", 2: "some", 3: "former"}).fillna("na")
    )
    # Season is not released for all cycles; placeholder so the covariate list is explicit.
    df["season"] = "unknown"

    keep = [
        "SEQN", "cycle", "LBXVIDMS", "event_cvd", "person_years",
        "age", "sex", "race_eth", "education", "bmi", "smoking", "season",
        "SDMVPSU", "SDMVSTRA", "WTMEC_POOLED",
    ]
    df = df[keep].dropna(subset=["bmi", "education"])
    flow["complete_case_final"] = len(df)
    flow["events"] = int(df["event_cvd"].sum())
    flow["person_years_total"] = float(df["person_years"].sum())

    WORK.mkdir(parents=True, exist_ok=True)
    df.to_parquet(WORK / "cohort.parquet", index=False)
    (WORK / "cohort_flow.json").write_text(json.dumps(flow, indent=2))
    print(json.dumps(flow, indent=2))
    print(f"\nwrote {WORK/'cohort.parquet'}  n={len(df)}  events={flow['events']}")


if __name__ == "__main__":
    try:
        build()
    except requests.HTTPError as e:
        print(f"download failed: {e}", file=sys.stderr)
        print("Check the file name for that cycle on the NHANES site; "
              "NCHS renames mortality files when the linkage year updates.", file=sys.stderr)
        sys.exit(1)
