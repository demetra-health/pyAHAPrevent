"""Tests for prevent_base function."""

import numpy as np
import pandas as pd

from pyahaprevent import prevent_base


class TestPreventBaseSingleValue:
    """Tests for prevent_base with single scalar values."""

    def test_female_example_1(self):
        """Test case from spec section 9.1 - Example 1."""
        result = prevent_base(
            sex=1,
            age=45,
            tc=200,
            hdl=60,
            sbp=120,
            dm=1,
            smoking=0,
            bmi=25,
            egfr=95,
            bptreat=0,
            statin=0,
        )
        assert len(result) == 1
        assert all(not pd.isna(val) for val in result.iloc[0])


class TestPreventBaseVectorized:
    """Tests for prevent_base with array inputs."""

    def test_array_input(self):
        """Test with array inputs."""
        result = prevent_base(
            sex=[1, 0, 1],
            age=[45, 50, 55],
            tc=[200, 220, 240],
            hdl=[60, 50, 55],
            sbp=[120, 130, 140],
            dm=[1, 0, 1],
            smoking=[0, 1, 0],
            bmi=[25, 30, 28],
            egfr=[95, 85, 75],
            bptreat=[0, 1, 0],
            statin=[0, 1, 0],
        )
        assert len(result) == 3
        assert all(
            col in result.columns
            for col in [
                "prevent_base_10yr_CVD",
                "prevent_base_10yr_ASCVD",
                "prevent_base_10yr_HF",
                "prevent_base_30yr_CVD",
                "prevent_base_30yr_ASCVD",
                "prevent_base_30yr_HF",
            ]
        )


class TestPreventBaseMissingValues:
    """Tests for prevent_base with missing values."""

    def test_missing_bmi_hf_nan(self):
        """Test case from spec section 9.1 - Example 3."""
        result = prevent_base(
            sex=1,
            age=39,
            tc=190,
            hdl=50,
            sbp=110,
            dm=0,
            smoking=0,
            bmi=np.nan,
            egfr=120,
            bptreat=0,
            statin=0,
        )
        row = result.iloc[0]
        # CVD/ASCVD should be computed (cholesterol provided): positions 0,1,3,4
        # HF should be NaN (BMI missing): positions 2,5
        assert all(
            not pd.isna(val)
            for val in [row.iloc[0], row.iloc[1], row.iloc[3], row.iloc[4]]
        )
        assert all(pd.isna(val) for val in [row.iloc[2], row.iloc[5]])

    def test_missing_hdl_statin_cvd_ascvd_nan(self):
        """Test case from spec section 9.1 - Example 4."""
        result = prevent_base(
            sex=0,
            age=58,
            tc=230,
            hdl=np.nan,
            sbp=150,
            dm=0,
            smoking=0,
            bmi=35,
            egfr=45,
            bptreat=1,
            statin=np.nan,
        )
        row = result.iloc[0]
        # CVD/ASCVD should be NaN (HDL/statin missing): positions 0,1,3,4
        # HF should be computed (BMI provided): positions 2,5
        assert all(
            pd.isna(val) for val in [row.iloc[0], row.iloc[1], row.iloc[3], row.iloc[4]]
        )
        assert all(not pd.isna(val) for val in [row.iloc[2], row.iloc[5]])
