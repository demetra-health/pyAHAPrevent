"""AHA PREVENT cardiovascular risk equations in Python.

Public API (per spec 02): ten functions, two per model.
- *_single: scalar inputs -> Dict[str, float]
- *_batch:  DataFrame input -> DataFrame output

See README.md and USAGE.md for usage examples.
"""

from pyahaprevent.api import (
    prevent_base_batch,
    prevent_base_single,
    prevent_full_batch,
    prevent_full_single,
    prevent_hba1c_batch,
    prevent_hba1c_single,
    prevent_sdi_batch,
    prevent_sdi_single,
    prevent_uacr_batch,
    prevent_uacr_single,
)

__all__ = [
    "prevent_base_single",
    "prevent_base_batch",
    "prevent_uacr_single",
    "prevent_uacr_batch",
    "prevent_hba1c_single",
    "prevent_hba1c_batch",
    "prevent_sdi_single",
    "prevent_sdi_batch",
    "prevent_full_single",
    "prevent_full_batch",
]
