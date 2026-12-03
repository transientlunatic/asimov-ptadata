"""The fixed-white likelihood against enterprise's, and against a dense calculation."""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.test_noise_fit_pta import _make_two_backend_fixture


def _dense(pta, x):
    """ln L from a QR of the whole augmented least-squares system, timing model flat."""
    sc = pta._signalcollections[0]
    params = pta.map_params(x)
    T = np.asarray(sc.get_basis(params), dtype=float)
    phi = np.asarray(sc.get_phi(params), dtype=float)
    ndiag = sc.get_ndiag(params)
    if hasattr(ndiag, "_jvec"):
        white = np.asarray(ndiag._nvec, dtype=float)
        epochs = np.zeros((white.size, len(ndiag._idxs)))
        for k, indices in enumerate(ndiag._idxs):
            epochs[np.asarray(indices, dtype=int), k] = 1.0
        T, phi = np.hstack([T, epochs]), np.append(phi, ndiag._jvec)
    else:
        white = np.asarray(ndiag, dtype=float)
    flat = phi > 1e30
    r = np.asarray(pta.get_residuals()[0], dtype=float)
    delay = pta.get_delay(params)[0]
    if delay is not None:
        r = r - delay
    K = T.shape[1]
    prec = np.where(flat, 0.0, 1.0 / phi)
    M = np.vstack([
        np.column_stack([T, r]) / np.sqrt(white)[:, None],
        np.column_stack([np.diag(np.sqrt(prec)), np.zeros(K)]),
    ])
    norm = np.linalg.norm(M[:, :K], axis=0)
    M[:, :K] /= norm
    R = np.linalg.qr(M, mode="r")
    logdet = (np.log(white).sum() + 2 * np.log(np.abs(np.diag(R)[:K])).sum() + 2 * np.log(norm).sum()
              + np.log(phi[~flat]).sum())
    return -0.5 * (R[K, K] ** 2 + logdet)


class FixedWhiteLikelihoodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from asimov_ptadata.noise_fit import _build_pta, _is_white
            cls.workdir = Path(tempfile.mkdtemp(prefix="stable-lnl-"))
            cls.par, cls.tim = par, tim = _make_two_backend_fixture(cls.workdir)
            cls.built = {
                low: _build_pta(par, [tim], red_noise_components=10, dm_noise_components=10,
                                dm_dips=[(54000, 54100)], low_frequency=low)[1]
                for low in (False, True)
            }
        except ImportError:  # pragma: no cover - the noise extra isn't installed
            raise unittest.SkipTest("enterprise not installed")
        cls.is_white = staticmethod(_is_white)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(getattr(cls, "workdir", "/nonexistent"), ignore_errors=True)

    def _vector(self, pta, log10_A, gamma, dip_amplitude=-6.0):
        values = []
        for name in pta.param_names:
            if name.endswith("efac"):
                values.append(1.1)
            elif name.endswith(("t2equad", "ecorr", "tnequad")):
                values.append(-6.5)
            elif "dmexp" in name:
                values.append({"Amp": dip_amplitude, "t0": 54050.0, "tau": 1.5}[name.rsplit("_", 1)[1]])
            elif name.endswith("log10_A"):
                values.append(log10_A)
            else:
                values.append(gamma)
        return np.array(values)

    def _points(self, pta):
        return [self._vector(pta, a, g, d) for a, g, d in
                [(-14.0, 3.0, -6.0), (-13.2, 4.3, -6.0), (-15.0, 1.5, -5.5), (-13.5, 6.0, -6.0), (-12.5, 5.0, -7.0)]]

    def _build(self, low):
        from asimov_ptadata.stable_likelihood import FixedWhiteLikelihood

        pta = self.built[low]
        points = self._points(pta)
        varying = [i for i, n in enumerate(pta.param_names) if not self.is_white(n)]
        return pta, points, FixedWhiteLikelihood(pta, points[0], varying)

    def test_matches_enterprise_on_the_k_over_T_basis(self):
        pta, points, like = self._build(False)
        offsets = [like(x) - pta.get_lnlikelihood(x) for x in points]
        np.testing.assert_allclose(offsets, offsets[0], rtol=0, atol=1e-5)

    def test_matches_a_dense_calculation_on_the_low_frequency_basis(self):
        pta, points, like = self._build(True)
        extreme = self._vector(pta, -11.0, 7.0)
        offsets = [like(x) - _dense(pta, x) for x in points + [extreme]]
        self.assertTrue(np.all(np.isfinite(offsets)))
        np.testing.assert_allclose(offsets[:-1], offsets[0], rtol=0, atol=1e-5)
        self.assertAlmostEqual(offsets[-1], offsets[0], delta=1e-6 * abs(_dense(pta, extreme)))

    def test_noise_fit_runs_on_the_low_frequency_basis(self):
        from asimov_ptadata.noise_fit import run_noise_fit

        for mode, status in (("par", "complete"), ("map", "complete"), ("sample", "failed")):
            with self.subTest(white_noise=mode):
                report = run_noise_fit(
                    self.par, [self.tim], self.workdir / mode, niter=300, burn=100, stage2_niter=300,
                    red_noise_components=5, dm_noise_components=5, seed=1, white_noise=mode, low_frequency=True,
                )
                self.assertEqual(report.status, status, report.notes)
                if status == "complete":
                    self.assertGreater(report.acceptance_fraction, 0.05)

    def test_changing_a_fixed_parameter_is_an_error(self):
        pta, points, like = self._build(True)
        changed = points[0].copy()
        changed[[i for i, n in enumerate(pta.param_names) if n.endswith("efac")][0]] = 2.0
        with self.assertRaises(ValueError):
            like(changed)


if __name__ == "__main__":
    unittest.main()
