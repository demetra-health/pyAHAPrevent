"""Docstring text shared by the 10 public API functions.

Kept in a separate module so ``api.py`` stays short and easy to scan. Each
string is a fully assembled numpy-style docstring; ``api.py`` attaches the
appropriate one to each function after definition.
"""

from __future__ import annotations

_COMMON_PARAMS = """\
Parameters
----------
sex : float
    Sex code. Valid values: ``0`` (male) or ``1`` (female). Any other value
    (including NaN) produces NaN for all six outputs.
age : float
    Age in years. Valid range: ``[30, 79]``. Values outside this range, or
    NaN, produce NaN for all six outputs. Values in ``(59, 79]`` additionally
    mask the three 30-year outputs.
tc : float
    Total cholesterol in mg/dL. Valid range: ``[130, 320]``. Out-of-range or
    NaN values mask the four CVD and ASCVD outputs.
hdl : float
    HDL cholesterol in mg/dL. Valid range: ``[20, 100]``. Out-of-range or NaN
    values mask the four CVD and ASCVD outputs.
sbp : float
    Systolic blood pressure in mmHg. Valid range: ``[90, 200]``. Out-of-range
    or NaN values mask all six outputs.
dm : float
    Diabetes status. Valid values: ``0`` (no) or ``1`` (yes). Any other value
    (including NaN) masks all six outputs.
smoking : float
    Current smoking status. Valid values: ``0`` (no) or ``1`` (yes). Any
    other value masks all six outputs.
bmi : float
    Body mass index in kg/m^2. Valid range: ``[18.5, 40)``. Out-of-range or
    NaN values mask the two Heart Failure outputs.
egfr : float
    Estimated glomerular filtration rate in mL/min/1.73 m^2. Must be positive.
    NaN or non-positive values mask all six outputs.
bptreat : float
    Hypertension treatment status. Valid values: ``0`` (no) or ``1`` (yes).
    Any other value masks all six outputs.
statin : float
    Statin use. Valid values: ``0`` (no) or ``1`` (yes). Any other value
    masks the four CVD and ASCVD outputs.\
"""

_ADDON_PARAMS = {
    "uacr": """\
uacr : float
    Urine albumin-creatinine ratio in mg/g. Must be ``>= 0``. A value below
    ``0.1`` is floored to ``0.1`` before log transformation (matching the R
    reference). ``NaN`` is valid: it triggers the "missing coefficient" path
    baked into the model. A negative value masks all six outputs.\
""",
    "hba1c": """\
hba1c : float
    Hemoglobin A1c in percent. Must be ``> 0``. ``NaN`` is valid and triggers
    the missing-coefficient path. A zero or negative value masks all six
    outputs.\
""",
    "sdi": """\
sdi : float
    Social Deprivation Index decile. Must be an integer in ``{1,...,10}``.
    ``NaN`` is valid (triggers the missing-coefficient path). Any other value
    (including fractional values like 5.5) masks all six outputs.\
""",
}

_SINGLE_RETURNS = """\
Returns
-------
dict of str to float
    Mapping of outcome name to predicted risk in percent. Keys:

    - ``prevent_{model}_10yr_CVD``   -- 10-year Total CVD risk (%).
    - ``prevent_{model}_10yr_ASCVD`` -- 10-year ASCVD risk (%).
    - ``prevent_{model}_10yr_HF``    -- 10-year Heart Failure risk (%).
    - ``prevent_{model}_30yr_CVD``   -- 30-year Total CVD risk (%).
    - ``prevent_{model}_30yr_ASCVD`` -- 30-year ASCVD risk (%).
    - ``prevent_{model}_30yr_HF``    -- 30-year Heart Failure risk (%).

    Values are ``NaN`` when the corresponding validation rule fails; see the
    Notes section and ``specs/03-rewrite-plan.md`` for the full rule table.\
"""

_BATCH_RETURNS = """\
Returns
-------
pandas.DataFrame
    DataFrame with the same number of rows as ``df`` and six columns:
    ``prevent_{model}_10yr_CVD``, ``_10yr_ASCVD``, ``_10yr_HF``,
    ``_30yr_CVD``, ``_30yr_ASCVD``, ``_30yr_HF`` (percent). Cells are ``NaN``
    where a validation rule fails for that row.

Raises
------
ValueError
    If any required column is missing from ``df``. Out-of-range numerical
    values never raise; they produce ``NaN`` in the affected output cells.\
"""

# Per-model (summary, add-on keys, optional notes) for *_single docstrings.
_SINGLE_SPEC = {
    "base": (
        "Predict cardiovascular risks for a single patient using the base model.",
        (),
        "The base model uses only clinical measurements (no UACR, HbA1c, or "
        "SDI). If one of those values is available, prefer "
        "``prevent_uacr_single``, ``prevent_hba1c_single``, "
        "``prevent_sdi_single``, or ``prevent_full_single`` for a more "
        "discriminating prediction.",
    ),
    "uacr": (
        "Predict cardiovascular risks using the base + UACR model.",
        ("uacr",),
        "``uacr = NaN`` is a supported path, not an error: the PREVENT "
        "equations include a pre-fit constant that is substituted for the "
        "UACR contribution when the measurement is unavailable. This differs "
        "numerically from a value of ``0``.",
    ),
    "hba1c": (
        "Predict cardiovascular risks using the base + HbA1c model.",
        ("hba1c",),
        "",
    ),
    "sdi": (
        "Predict cardiovascular risks using the base + SDI model.",
        ("sdi",),
        "",
    ),
    "full": (
        "Predict cardiovascular risks using the full model.",
        ("uacr", "hba1c", "sdi"),
        "The full model combines all three optional predictors (UACR, HbA1c, "
        "SDI) on top of the base clinical inputs. Any or all of the optional "
        "inputs may be ``NaN``, in which case the missing-coefficient path is "
        "used for each.",
    ),
}

# Per-model (summary, column-description) for *_batch docstrings.
_BATCH_SPEC = {
    "base": (
        "Predict cardiovascular risks for a DataFrame of patients (base model).",
        "Must contain the 11 base columns: ``sex``, ``age``, ``tc``, ``hdl``, "
        "``sbp``, ``dm``, ``smoking``, ``bmi``, ``egfr``, ``bptreat``, ``statin``.",
    ),
    "uacr": (
        "Batch prediction using the base + UACR model.",
        "Must contain the 11 base columns plus ``uacr``. See "
        "``prevent_uacr_single`` for per-column semantics.",
    ),
    "hba1c": (
        "Batch prediction using the base + HbA1c model.",
        "Must contain the 11 base columns plus ``hba1c``. See "
        "``prevent_hba1c_single`` for per-column semantics.",
    ),
    "sdi": (
        "Batch prediction using the base + SDI model.",
        "Must contain the 11 base columns plus ``sdi``. See "
        "``prevent_sdi_single`` for per-column semantics.",
    ),
    "full": (
        "Batch prediction using the full model.",
        "Must contain the 11 base columns plus ``uacr``, ``hba1c``, ``sdi``. "
        "See ``prevent_full_single`` for per-column semantics.",
    ),
}


def _build_single_doc(model: str) -> str:
    summary, addon_keys, notes_body = _SINGLE_SPEC[model]
    parts = [summary, _COMMON_PARAMS]
    if addon_keys:
        parts.append("\n\n".join(_ADDON_PARAMS[k] for k in addon_keys))
    parts.append(_SINGLE_RETURNS.replace("{model}", model))
    if notes_body:
        parts.append("Notes\n-----\n" + notes_body)
    return "\n\n".join(parts)


def _build_batch_doc(model: str) -> str:
    summary, columns_desc = _BATCH_SPEC[model]
    header = (
        f"Parameters\n----------\ndf : pandas.DataFrame\n    {columns_desc}\n"
        "    Column dtype must be numeric; ``NaN`` denotes missing."
    )
    return "\n\n".join([summary, header, _BATCH_RETURNS.replace("{model}", model)])


SINGLE_DOCS = {m: _build_single_doc(m) for m in _SINGLE_SPEC}
BATCH_DOCS = {m: _build_batch_doc(m) for m in _BATCH_SPEC}
