"""``aoutc`` must be loaded as tempo2 loads it: no observatory clock correction."""

import tempfile
import unittest
from pathlib import Path


class TestAOUTC(unittest.TestCase):
    def test_aoutc_has_no_observatory_clock_and_arecibo_is_unchanged(self):
        from pint.observatory import get_observatory

        from asimov_ptadata.sites import register_tempo2_sites

        before = list(get_observatory("arecibo").clock_files)
        register_tempo2_sites()
        register_tempo2_sites()  # repeatable
        for name in ("AOUTC", "aoutc"):
            self.assertEqual(get_observatory(name).name, "aoutc")
            self.assertEqual(list(get_observatory(name).clock_files), [])
        self.assertEqual(list(get_observatory("ao").clock_files), before)

    def test_load_toas_applies_no_site_correction_to_an_aoutc_toa(self):
        from asimov_ptadata.reduce import load_toas

        with tempfile.TemporaryDirectory() as d:
            par = Path(d) / "x.par"
            par.write_text(
                "PSR J0000+0000\nRAJ 19:39:38.56\nDECJ 21:34:59.1\nF0 641.928\nPEPOCH 53000\n"
                "DM 71.0\nEPHEM DE421\nCLK TT(BIPM2019)\nUNITS TDB\n"
            )
            tim = Path(d) / "x.tim"
            # 1987: before GPS, where applying Arecibo's clock file goes badly wrong.
            tim.write_text("FORMAT 1\n x 1430.0 47000.500000000000000 1.0 AOUTC\n")
            try:
                _, toas = load_toas(par, [tim])[:2]
            except OSError as exc:  # pragma: no cover - no ephemeris offline
                self.skipTest(f"ephemeris or clock files unavailable: {exc!r}")
        correction = float(toas.table["flags"][0].get("clkcorr", 0.0))
        # only TT(BIPM) - TAI remains, tens of microseconds
        self.assertLess(abs(correction), 1e-4)


if __name__ == "__main__":
    unittest.main()
