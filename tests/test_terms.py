"""Unit tests for the standardized term builder."""

from __future__ import annotations

import numpy as np

from pyahaprevent.terms import build_terms


def _basic_inputs():
    return dict(
        sex=np.array([1.0]),
        age=np.array([55.0]),
        tc=np.array([200.0]),
        hdl=np.array([50.0]),
        sbp=np.array([130.0]),
        dm=np.array([0.0]),
        smoking=np.array([0.0]),
        bmi=np.array([30.0]),
        egfr=np.array([90.0]),
        bptreat=np.array([0.0]),
        statin=np.array([0.0]),
    )


class TestStandardizedTerms:
    def test_age_std_at_reference(self):
        t = build_terms(**_basic_inputs())
        # age=55 -> age_std = 0
        assert t["age_std"][0] == 0.0
        assert t["age_std_sq"][0] == 0.0

    def test_age_std_scale(self):
        inp = _basic_inputs()
        inp["age"] = np.array([65.0])
        t = build_terms(**inp)
        assert t["age_std"][0] == 1.0
        assert t["age_std_sq"][0] == 1.0

    def test_sbp_piecewise(self):
        # sbp=130: sbp_high=(130-130)/20=0; sbp_low=(110-110)/20=0
        t = build_terms(**_basic_inputs())
        assert t["sbp_high"][0] == 0.0
        assert t["sbp_low"][0] == 0.0

        inp = _basic_inputs()
        inp["sbp"] = np.array([100.0])
        t = build_terms(**inp)
        # min(100,110)=100 -> sbp_low = (100-110)/20 = -0.5
        # max(100,110)=110 -> sbp_high = (110-130)/20 = -1.0
        assert np.isclose(t["sbp_low"][0], -0.5)
        assert np.isclose(t["sbp_high"][0], -1.0)

    def test_egfr_piecewise(self):
        # egfr=90 -> egfr_low = (60-60)/-15 = 0; egfr_high = (90-90)/-15 = 0
        t = build_terms(**_basic_inputs())
        assert t["egfr_low"][0] == 0.0
        assert t["egfr_high"][0] == 0.0

        inp = _basic_inputs()
        inp["egfr"] = np.array([45.0])
        t = build_terms(**inp)
        # egfr_low = (45-60)/-15 = 1; egfr_high = (60-90)/-15 = 2
        assert np.isclose(t["egfr_low"][0], 1.0)
        assert np.isclose(t["egfr_high"][0], 2.0)

    def test_bmi_piecewise(self):
        # bmi=30 -> bmi_low=(30-25)/5=1; bmi_high=(30-30)/5=0
        t = build_terms(**_basic_inputs())
        assert np.isclose(t["bmi_low"][0], 1.0)
        assert t["bmi_high"][0] == 0.0

        inp = _basic_inputs()
        inp["bmi"] = np.array([35.0])
        t = build_terms(**inp)
        # bmi_low=(min(35,30)-25)/5=1; bmi_high=(35-30)/5=1
        assert np.isclose(t["bmi_low"][0], 1.0)
        assert np.isclose(t["bmi_high"][0], 1.0)

    def test_nonhdl_variants(self):
        # nonhdl_cvd uses mmol(tc-hdl), nonhdl_ascvd uses mmol(tc)-mmol(hdl).
        # Mathematically identical but both are computed.
        t = build_terms(**_basic_inputs())
        assert np.isclose(t["nonhdl_cvd"][0], t["nonhdl_ascvd"][0])

    def test_addons_absent_produce_is_nan_true(self):
        t = build_terms(**_basic_inputs())
        assert t["uacr_is_nan"][0]
        assert t["hba1c_is_nan"][0]
        assert t["sdi_is_nan"][0]

    def test_addons_present_numeric(self):
        inp = _basic_inputs()
        t = build_terms(
            **inp, uacr=np.array([10.0]), hba1c=np.array([5.3]), sdi=np.array([5.0])
        )
        assert not t["uacr_is_nan"][0]
        assert not t["hba1c_is_nan"][0]
        assert not t["sdi_is_nan"][0]
        # hba1c=5.3, dm=0 -> hba1c_dm = 0, hba1c_nodm = 0
        assert np.isclose(t["hba1c_dm"][0], 0.0)
        assert np.isclose(t["hba1c_nodm"][0], 0.0)
        # sdi=5 -> sdicat=1 -> sdi_t1=(2-1)*1=1, sdi_t2=(1-1)*0.5=0
        assert np.isclose(t["sdi_t1"][0], 1.0)
        assert np.isclose(t["sdi_t2"][0], 0.0)
