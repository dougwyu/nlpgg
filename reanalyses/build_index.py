"""Check every reanalyses/<key>/summary.yaml and build the SI index from them.

Usage (from the repository root):
    python reanalyses/build_index.py          # check, then write INDEX.md and index.csv
    python reanalyses/build_index.py --check  # check only; exit 1 if any summary is invalid

Per-paper pull requests do not commit INDEX.md or index.csv: they are rebuilt on
main after merging, so that parallel pull requests never conflict.
The schema is described in reanalyses/README.md.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SKIP = {"TEMPLATE"}

STATUS = {"fitted", "descriptive", "screened_out"}
DATA_TYPES = {"mixture_mean_fitness", "type_fitness", "frequency_change",
              "benefit_vs_group_size", "equilibrium_frequency", "other"}
SCREEN_REASONS = {"too_few_levels", "no_identifiable_group", "density_confounded",
                  "non_isogenic", "regulatory_layer", "over_aggregated", "wrong_quantity",
                  "no_data_available", "other"}
LINEAR_NULL = {"rejected", "not_rejected", "inconclusive", "not_tested"}
STATISTICS = {"AICc", "AIC", "chi2", "misfit", "none"}
REQUIRED = ["key", "status", "citation", "doi", "taxon", "system", "data_type", "data_source",
            "licence", "found_via", "original_frame", "screen_reason", "analysis",
            "linear_null", "headline", "main_text_candidate"]
KEY_RE = re.compile(r"^[a-z]+[0-9]{4}[a-z]?$")


def folders() -> list[Path]:
    return sorted(p for p in HERE.iterdir()
                  if p.is_dir() and p.name not in SKIP and not p.name.startswith((".", "_")))


def load(folder: Path) -> dict:
    with open(folder / "summary.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def validate(folder: Path) -> list[str]:
    """Return a list of problems with one reanalysis folder (empty if it is valid)."""
    if not (folder / "summary.yaml").exists():
        return ["no summary.yaml"]
    errors = []
    if not (folder / "README.md").exists():
        errors.append("no README.md")
    try:
        d = load(folder)
    except yaml.YAMLError as e:
        return errors + [f"summary.yaml does not parse: {e}"]
    if not isinstance(d, dict):
        return errors + ["summary.yaml is not a mapping"]

    for field in REQUIRED:
        if field not in d:
            errors.append(f"missing field `{field}`")
    if errors:
        return errors

    if d["key"] != folder.name:
        errors.append(f"key `{d['key']}` does not match folder name `{folder.name}`")
    if not KEY_RE.match(folder.name):
        errors.append(f"folder name `{folder.name}` is not surname + year (lowercase ASCII)")
    if d["status"] not in STATUS:
        errors.append(f"status `{d['status']}` not one of {sorted(STATUS)}")
    types = d["data_type"] if isinstance(d["data_type"], list) else [d["data_type"]]
    for t in types:
        if t not in DATA_TYPES:
            errors.append(f"data_type `{t}` not one of {sorted(DATA_TYPES)}")
    if str(d["doi"]).lower().startswith(("http", "doi:")):
        errors.append("doi should be bare, e.g. 10.1038/nature07921")
    if d["linear_null"] not in LINEAR_NULL:
        errors.append(f"linear_null `{d['linear_null']}` not one of {sorted(LINEAR_NULL)}")

    if d["status"] == "screened_out":
        if d["screen_reason"] not in SCREEN_REASONS:
            errors.append(f"screened_out needs screen_reason from {sorted(SCREEN_REASONS)}")
    elif d["screen_reason"] is not None:
        errors.append("screen_reason must be null unless status is screened_out")

    if d["status"] != "screened_out":
        if not d["analysis"]:
            errors.append("analysis path missing")
        elif not (ROOT / d["analysis"]).exists():
            errors.append(f"analysis path `{d['analysis']}` does not exist")

    mtc = d["main_text_candidate"]
    if not (isinstance(mtc, dict) and isinstance(mtc.get("flag"), bool) and mtc.get("reason")):
        errors.append("main_text_candidate needs `flag` (true/false) and `reason`")

    comp = d.get("comparison")
    if comp is not None:
        if comp.get("statistic") not in STATISTICS:
            errors.append(f"comparison.statistic not one of {sorted(STATISTICS)}")
        delta = comp.get("delta_linear_minus_alt")
        if delta is not None and not isinstance(delta, (int, float)):
            errors.append("comparison.delta_linear_minus_alt must be a number or null")
    return errors


def _delta(d: dict) -> str:
    comp = d.get("comparison") or {}
    delta = comp.get("delta_linear_minus_alt")
    if delta is None:
        return ""
    return f"{delta:+.1f} {comp.get('statistic', '')}".strip()


def _cell(text) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


COLUMNS = ["key", "status", "taxon", "system", "data_type", "linear_null", "delta",
           "screen_reason", "main_text_candidate", "headline", "doi", "analysis"]


def rows(summaries: list[dict]) -> list[dict]:
    out = []
    for d in summaries:
        types = d["data_type"] if isinstance(d["data_type"], list) else [d["data_type"]]
        out.append({
            "key": d["key"], "status": d["status"], "taxon": d["taxon"], "system": d["system"],
            "data_type": ", ".join(types), "linear_null": d["linear_null"], "delta": _delta(d),
            "screen_reason": d["screen_reason"] or "",
            "main_text_candidate": "yes" if d["main_text_candidate"]["flag"] else "",
            "headline": d["headline"], "doi": d["doi"], "analysis": d["analysis"] or "",
        })
    return out


def write_index(summaries: list[dict]) -> None:
    table = rows(summaries)
    with open(HERE / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(table)

    n = {s: sum(r["status"] == s for r in table) for s in STATUS}
    rejected = sum(r["linear_null"] == "rejected" for r in table if r["status"] == "fitted")
    lines = [
        "# Reanalysis index",
        "",
        "Generated by `python reanalyses/build_index.py` from the `summary.yaml` files. Do not edit by hand.",
        "",
        f"{len(table)} papers: {n['fitted']} fitted, {n['descriptive']} descriptive, "
        f"{n['screened_out']} screened out. The linear null is rejected in {rejected} of the "
        f"{n['fitted']} fitted. Delta is AIC(c)(linear) minus AIC(c)(alternative), so positive "
        "favours the nonlinear alternative.",
        "",
        "| key | status | taxon | system | data | linear null | delta | main text? | headline |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table:
        status = r["status"] if r["status"] != "screened_out" else f"screened out ({r['screen_reason']})"
        lines.append("| " + " | ".join(_cell(v) for v in [
            f"[{r['key']}]({r['key']}/README.md)", status, r["taxon"], r["system"], r["data_type"],
            r["linear_null"].replace("_", " "), r["delta"], r["main_text_candidate"], r["headline"],
        ]) + " |")
    (HERE / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    problems = {f.name: validate(f) for f in folders()}
    bad = {k: v for k, v in problems.items() if v}
    for key, errs in bad.items():
        for e in errs:
            print(f"{key}: {e}", file=sys.stderr)
    if bad:
        print(f"{len(bad)} of {len(problems)} summaries invalid", file=sys.stderr)
        return 1
    print(f"{len(problems)} summaries valid")
    if "--check" not in argv:
        write_index([load(f) for f in folders()])
        print("wrote reanalyses/INDEX.md and reanalyses/index.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
