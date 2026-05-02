"""Expression-level parsing for the R coefficient extractor.

Knows how to turn one ``logor_<outcome> = <expr>`` assignment into a dict
of ``{term_name: coefficient_value}``. Does not know about R source file
structure -- see ``r_source_walker.py`` for that.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# Term-expression catalog. Keys are YAML coefficient names; values are the
# whitespace-stripped R expressions that follow the "<coef>*" prefix. Match
# the longest-specific patterns first.
_NONHDL_ASCVD = r"\(\(mmol_conversion\(tc\)-mmol_conversion\(hdl\)\)-3\.5\)"
TERM_PATTERNS: List[Tuple[str, str]] = [
    # Interactions starting with (age-55)/10 -- match BEFORE plain `age`.
    ("age_nonhdl", r"^\(age-55\)/10\*\(mmol_conversion\(tc-hdl\)-3\.5\)$"),
    ("age_nonhdl", r"^\(age-55\)/10\*" + _NONHDL_ASCVD + r"$"),
    ("age_hdl", r"^\(age-55\)/10\*\(mmol_conversion\(hdl\)-1\.3\)/\(?0\.3\)?$"),
    ("age_sbp", r"^\(age-55\)/10\*\(max\(sbp,110\)-130\)/20$"),
    ("age_dm", r"^\(age-55\)/10\*\(dm\)$"),
    ("age_smoking", r"^\(age-55\)/10\*\(smoking\)$"),
    ("age_egfr", r"^\(age-55\)/10\*\(min\(egfr,60\)-60\)/\(-15\)$"),
    ("age_bmi", r"^\(age-55\)/10\*\(max\(bmi,30\)-30\)/5$"),
    # Statin / bptreat interactions.
    ("bptreat_sbp", r"^\(bptreat\)\*\(max\(sbp,110\)-130\)/20$"),
    ("statin_nonhdl", r"^\(statin\)\*\(mmol_conversion\(tc-hdl\)-3\.5\)$"),
    ("statin_nonhdl", r"^\(statin\)\*" + _NONHDL_ASCVD + r"$"),
    # Age squared (30yr only).
    ("age_sq", r"^\(\(\(age-55\)/10\)\^2\)$"),
    ("age_sq", r"^\(\(age-55\)/10\)\^2$"),
    # Plain age term (must match AFTER interactions starting with (age-55)/10).
    ("age", r"^\(age-55\)/10$"),
    ("age", r"^\(\(age-55\)/10\)$"),
    # Cholesterol.
    ("nonhdl", r"^\(mmol_conversion\(tc-hdl\)-3\.5\)$"),
    ("nonhdl", r"^" + _NONHDL_ASCVD + r"$"),
    ("hdl", r"^\(mmol_conversion\(hdl\)-1\.3\)/\(?0\.3\)?$"),
    # Piecewise physiological terms.
    ("sbp_low", r"^\(min\(sbp,110\)-110\)/20$"),
    ("sbp_high", r"^\(max\(sbp,110\)-130\)/20$"),
    ("egfr_low", r"^\(min\(egfr,60\)-60\)/\(-15\)$"),
    ("egfr_high", r"^\(max\(egfr,60\)-90\)/\(-15\)$"),
    ("bmi_low", r"^\(min\(bmi,30\)-25\)/5$"),
    ("bmi_high", r"^\(max\(bmi,30\)-30\)/5$"),
    # Binary indicators.
    ("dm", r"^\(dm\)$"),
    ("smoking", r"^\(smoking\)$"),
    ("bptreat", r"^\(bptreat\)$"),
    ("statin", r"^\(statin\)$"),
]

FLOAT_RE = r"[-+]?\d*\.?\d+"


def strip_ws(s: str) -> str:
    return re.sub(r"\s+", "", s)


def split_on_top_level_operators(expr: str) -> List[Tuple[str, str]]:
    """Split an R expression into ``(sign, term)`` pairs on top-level
    ``+``/``-`` operators. Paren-depth-aware.
    """
    terms: List[Tuple[str, str]] = []
    depth = 0
    buf: List[str] = []
    sign = "+"
    i = 0
    while i < len(expr) and expr[i] in " \n\t":
        i += 1
    if i < len(expr) and expr[i] in "+-":
        sign = expr[i]
        i += 1
    while i < len(expr):
        c = expr[i]
        if c == "(":
            depth += 1
            buf.append(c)
        elif c == ")":
            depth -= 1
            buf.append(c)
        elif c in "+-" and depth == 0 and buf and buf[-1] not in "*/^(":
            terms.append((sign, "".join(buf).strip()))
            sign = c
            buf = []
        else:
            buf.append(c)
        i += 1
    if buf:
        terms.append((sign, "".join(buf).strip()))
    return terms


def parse_coef_and_expr(sign: str, term: str) -> Optional[Tuple[float, str]]:
    """Split a term like ``0.7939329*(age-55)/10`` into ``(coef, rest)``.
    Handles both ``0.123*...`` and ``(-0.123)*...``.
    """
    term = term.strip()
    if not term:
        return None
    m = re.match(r"^\(\s*(" + FLOAT_RE + r")\s*\)\s*\*\s*(.+)$", term, flags=re.DOTALL)
    if not m:
        m = re.match(r"^(" + FLOAT_RE + r")\s*\*\s*(.+)$", term, flags=re.DOTALL)
    if not m:
        return None
    coef = float(m.group(1))
    rest = m.group(2)
    if sign == "-":
        coef = -coef
    return coef, rest


def classify_term(expr_ws_stripped: str) -> str:
    for name, pattern in TERM_PATTERNS:
        if re.match(pattern, expr_ws_stripped):
            return name
    raise ValueError(f"Unrecognised term expression: {expr_ws_stripped!r}")


def parse_expression(expr: str, extract_addons_fn) -> Dict[str, float]:
    """Parse one full ``logor_<outcome> = <expr>`` expression.

    ``extract_addons_fn`` is a callable ``(text) -> (stripped_text, addons)``
    that handles the uacr/hba1c/sdi conditional blocks.
    """
    main_text, addons = extract_addons_fn(expr)
    coefs: Dict[str, float] = {}
    for sign, term_text in split_on_top_level_operators(main_text):
        if not term_text:
            continue
        term_ws = strip_ws(term_text)
        # Is this the intercept? (bare number possibly wrapped in parens)
        m = re.fullmatch(r"\(?(" + FLOAT_RE + r")\)?", term_ws)
        if m:
            value = float(m.group(1))
            if sign == "-":
                value = -value
            if "intercept" in coefs:
                raise ValueError("Duplicate intercept")
            coefs["intercept"] = value
            continue
        parsed = parse_coef_and_expr(sign, term_text)
        if parsed is None:
            raise ValueError(f"Cannot parse term: {term_text!r}")
        coef, rest = parsed
        name = classify_term(strip_ws(rest))
        if name in coefs:
            raise ValueError(f"Duplicate term {name} in expression")
        coefs[name] = coef
    coefs.update(addons)
    return coefs
