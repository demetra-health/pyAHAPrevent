"""Helper functions for AHA PREVENT equations."""

import numpy as np


def mmol_conversion(cholesterol: np.ndarray) -> np.ndarray:
    """Convert cholesterol from mg/dL to mmol/L.

    Parameters
    ----------
    cholesterol : np.ndarray
        Cholesterol values in mg/dL

    Returns
    -------
    np.ndarray
        Cholesterol values in mmol/L

    """
    return 0.02586 * cholesterol


def adjust_uacr(uacr: np.ndarray) -> np.ndarray:
    """Adjust UACR values by flooring values in [0, 0.1) to 0.1.

    Parameters
    ----------
    uacr : np.ndarray
        Urine albumin-creatinine ratio values (mg/g)

    Returns
    -------
    np.ndarray
        Adjusted UACR values

    Notes
    -----
    - Values >= 0.1 are returned as-is
    - Values in [0, 0.1) are floored to 0.1
    - NaN values remain NaN

    """
    result = uacr.copy()
    mask = (~np.isnan(result)) & (result < 0.1)
    result[mask] = 0.1
    return result


def sdicat(sdi: np.ndarray) -> np.ndarray:
    """Convert SDI decile (1-10) to tertile category (0, 1, 2).

    Parameters
    ----------
    sdi : np.ndarray
        Social Deprivation Index decile values (integer 1-10)

    Returns
    -------
    np.ndarray
        SDI tertile categories (0, 1, or 2)

    Notes
    -----
    - Deciles 1, 2, 3 -> tertile 0
    - Deciles 4, 5, 6 -> tertile 1
    - Deciles 7, 8, 9, 10 -> tertile 2
    - NaN values remain NaN

    """
    result = np.full_like(sdi, np.nan, dtype=float)
    mask_0 = (~np.isnan(sdi)) & (sdi >= 1) & (sdi < 4)
    mask_1 = (~np.isnan(sdi)) & (sdi >= 4) & (sdi < 7)
    mask_2 = (~np.isnan(sdi)) & (sdi >= 7) & (sdi <= 10)
    result[mask_0] = 0
    result[mask_1] = 1
    result[mask_2] = 2
    return result
