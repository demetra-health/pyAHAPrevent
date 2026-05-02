"""CLI for auditing YAML coefficients against the R source.

Usage
-----
    python scripts/extract_r_coefficients.py            # report diffs
    python scripts/extract_r_coefficients.py --report   # list all terms
    python scripts/extract_r_coefficients.py --fix      # rewrite YAMLs

Parsing lives in ``r_parser.py`` and ``r_source_walker.py``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from r_source_walker import OUTCOMES, extract_all

REPO_ROOT = Path(__file__).resolve().parent.parent
YAML_DIR = REPO_ROOT / "pyahaprevent" / "coefficients"

# Key ordering used when rewriting YAML files. Matches the convention of
# the existing repository YAMLs (addons in order sdi, uacr, hba1c).
_ORDERED_TERMS: List[str] = [
    "intercept",
    "age",
    "age_sq",
    "nonhdl",
    "hdl",
    "sbp_low",
    "sbp_high",
    "dm",
    "smoking",
    "bmi_low",
    "bmi_high",
    "egfr_low",
    "egfr_high",
    "bptreat",
    "statin",
    "bptreat_sbp",
    "statin_nonhdl",
    "age_nonhdl",
    "age_hdl",
    "age_sbp",
    "age_dm",
    "age_smoking",
    "age_bmi",
    "age_egfr",
    "sdi_term1",
    "sdi_term2",
    "sdi_missing",
    "uacr",
    "uacr_missing",
    "hba1c_dm",
    "hba1c_nodm",
    "hba1c_missing",
]


def compare_to_yaml(
    r_coefs: Dict[str, Dict[str, Dict[str, float]]],
    tol: float = 1e-10,
) -> List[Tuple[str, str, str, Optional[float], Optional[float]]]:
    diffs: List[Tuple[str, str, str, Optional[float], Optional[float]]] = []
    for model_sex, outcomes in r_coefs.items():
        yaml_data = yaml.safe_load((YAML_DIR / f"{model_sex}.yaml").read_text())
        for outcome, r_terms in outcomes.items():
            yaml_terms = yaml_data.get(outcome, {}) or {}
            for key in sorted(set(r_terms) | set(yaml_terms)):
                r_val = r_terms.get(key)
                y_val = yaml_terms.get(key)
                if r_val is None or y_val is None:
                    diffs.append((model_sex, outcome, key, r_val, y_val))
                elif not math.isclose(r_val, y_val, abs_tol=tol):
                    diffs.append((model_sex, outcome, key, r_val, y_val))
    return diffs


def write_yaml(model_sex: str, data: Dict[str, Dict[str, float]]) -> None:
    lines: List[str] = []
    for outcome in OUTCOMES:
        lines.append(f"{outcome}:")
        terms = data[outcome]
        for key in _ORDERED_TERMS:
            if key in terms:
                lines.append(f"  {key}: {terms[key]}")
        lines.append("")
    (YAML_DIR / f"{model_sex}.yaml").write_text("\n".join(lines).rstrip() + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="store_true", help="List all extracted terms.")
    ap.add_argument("--fix", action="store_true", help="Rewrite YAML to match R.")
    args = ap.parse_args()

    r_coefs = extract_all()
    diffs = compare_to_yaml(r_coefs)

    if args.report:
        for ms in sorted(r_coefs):
            for outcome in OUTCOMES:
                print(f"{ms}/{outcome}: {sorted(r_coefs[ms][outcome])}")

    if not diffs:
        print("OK: all 1500+ coefficients match between R source and YAML files.")
        return 0

    print(f"Found {len(diffs)} discrepancies:")
    for ms, outcome, term, r_val, y_val in diffs:
        print(f"  {ms}/{outcome}/{term}: R={r_val!r:<18}  YAML={y_val!r}")

    if args.fix:
        affected = sorted({d[0] for d in diffs})
        print(f"\nRewriting {len(affected)} YAML file(s): {affected}")
        for ms in affected:
            write_yaml(ms, r_coefs[ms])
        print("Done. Re-run the full test suite to confirm.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
