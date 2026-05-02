"""Addon-block extraction and R-source walking for the coefficient extractor.

R stores the uacr/hba1c/sdi contributions inside ``if(!(is.na(X))){present}
else if(is.na(X)){missing}`` blocks. This module extracts those blocks and
exposes ``extract_all()`` which walks the whole R source to produce the
full ``{model_sex: {outcome: {term: value}}}`` tree.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

from r_parser import FLOAT_RE, parse_expression, strip_ws

REPO_ROOT = Path(__file__).resolve().parent.parent
R_SOURCE = REPO_ROOT / "references" / "AHAprevent" / "R" / "AHA_prevent_equations.R"

MODELS = ("base", "full", "uacr", "hba1c", "sdi")
OUTCOMES = ("10yr_CVD", "10yr_ASCVD", "10yr_HF", "30yr_CVD", "30yr_ASCVD", "30yr_HF")

_ADDON_OPENING = re.compile(
    r"if\s*\(\s*!\s*\(\s*is\.na\s*\(\s*(uacr|hba1c|sdi)\s*\)\s*\)\s*\)\s*\{"
)


def _find_matching_brace(text: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Unmatched brace at {open_pos}")


def _parse_present(var: str, body: str, addons: Dict[str, float]) -> None:
    body_ws = strip_ws(body)
    if var == "uacr":
        m = re.match(r"^(" + FLOAT_RE + r")\*log\(adjust\(uacr\)\)$", body_ws)
        if not m:
            raise ValueError(f"Cannot parse uacr present body: {body_ws!r}")
        addons["uacr"] = float(m.group(1))
    elif var == "hba1c":
        m = re.match(
            r"^(" + FLOAT_RE + r")\*\(hba1c-5\.3\)\*\(dm\)"
            r"\+(" + FLOAT_RE + r")\*\(hba1c-5\.3\)\*\(1-dm\)$",
            body_ws,
        )
        if not m:
            raise ValueError(f"Cannot parse hba1c present body: {body_ws!r}")
        addons["hba1c_dm"] = float(m.group(1))
        addons["hba1c_nodm"] = float(m.group(2))
    elif var == "sdi":
        m = re.match(
            r"^(" + FLOAT_RE + r")\*\(?\(2-sdicat\(sdi\)\)\*\(sdicat\(sdi\)\)\)?"
            r"\+(" + FLOAT_RE + r")"
            r"\*\(?\(sdicat\(sdi\)-1\)\*\(0\.5\*sdicat\(sdi\)\)\)?$",
            body_ws,
        )
        if not m:
            raise ValueError(f"Cannot parse sdi present body: {body_ws!r}")
        addons["sdi_term1"] = float(m.group(1))
        addons["sdi_term2"] = float(m.group(2))


def _parse_missing(var: str, body: str, addons: Dict[str, float]) -> None:
    body_ws = strip_ws(body)
    m = re.match(r"^\(*(" + FLOAT_RE + r")\)*$", body_ws)
    if not m:
        raise ValueError(f"Cannot parse {var} missing body: {body_ws!r}")
    addons[f"{var}_missing"] = float(m.group(1))


def extract_addon_blocks(text: str) -> Tuple[str, Dict[str, float]]:
    """Remove addon conditional blocks from ``text`` and return the cleaned
    text along with the extracted coefficients."""
    addons: Dict[str, float] = {}
    chunks = []
    i = 0
    while True:
        m = _ADDON_OPENING.search(text, i)
        if not m:
            chunks.append(text[i:])
            break
        var = m.group(1)
        prefix = text[i : m.start()].rstrip()
        m2 = re.match(r"^(.*?)([+\-])\s*\(?\s*$", prefix, flags=re.DOTALL)
        if m2:
            prefix = m2.group(1)
        chunks.append(prefix)
        open_brace = m.end() - 1
        close_brace = _find_matching_brace(text, open_brace)
        _parse_present(var, text[open_brace + 1 : close_brace], addons)
        rest = text[close_brace + 1 :]
        m3 = re.match(
            r"\s*else\s+if\s*\(\s*is\.na\s*\(\s*" + var + r"\s*\)\s*\)\s*\{", rest
        )
        if not m3:
            raise ValueError(f"Expected else-if for {var}")
        missing_open = close_brace + 1 + m3.end() - 1
        missing_close = _find_matching_brace(text, missing_open)
        _parse_missing(var, text[missing_open + 1 : missing_close], addons)
        i = missing_close + 1
        # Consume optional wrapping ')' used by the full model.
        j = i
        while j < len(text) and text[j] in " \n\t":
            j += 1
        if j < len(text) and text[j] == ")":
            i = j + 1
    return "".join(chunks), addons


def _parse_outcome_body(branch_body: str, outcome: str) -> Dict[str, float]:
    start_match = re.search(r"logor_" + outcome + r"\s*=\s*", branch_body)
    if not start_match:
        raise ValueError(f"Outcome {outcome} not found in branch")
    start = start_match.end()
    end_match = re.search(r"\n\s*logor_", branch_body[start:])
    end = len(branch_body) if not end_match else start + end_match.start()
    expr = branch_body[start:end].rstrip()
    return parse_expression(expr, extract_addon_blocks)


def extract_all() -> Dict[str, Dict[str, Dict[str, float]]]:
    """Walk the R source and return ``coefs[model_sex][outcome][term] = value``."""
    text = R_SOURCE.read_text()
    result: Dict[str, Dict[str, Dict[str, float]]] = {}
    for model in MODELS:
        fn_match = re.search(
            r"^pred_risk_" + model + r"\s*<-\s*function\s*\([^)]*\)\s*\{",
            text,
            flags=re.MULTILINE,
        )
        if not fn_match:
            raise ValueError(f"Could not find function pred_risk_{model}")
        fn_open = fn_match.end() - 1
        fn_close = _find_matching_brace(text, fn_open)
        fn_body = text[fn_open + 1 : fn_close]
        branch = re.search(r"if\s*\(\s*sex\s*==\s*1\s*\)\s*\{", fn_body)
        if not branch:
            raise ValueError(f"Could not find sex branch in pred_risk_{model}")
        female_open = branch.end() - 1
        female_close = _find_matching_brace(fn_body, female_open)
        female_body = fn_body[female_open + 1 : female_close]
        rest = fn_body[female_close + 1 :]
        else_match = re.search(r"else\s*\{", rest)
        if not else_match:
            raise ValueError(f"Could not find else branch in pred_risk_{model}")
        male_open = else_match.end() - 1
        male_close = _find_matching_brace(rest, male_open)
        male_body = rest[male_open + 1 : male_close]
        for sex_label, body in (("female", female_body), ("male", male_body)):
            key = f"{model}_{sex_label}"
            result[key] = {
                outcome: _parse_outcome_body(body, outcome) for outcome in OUTCOMES
            }
    return result
