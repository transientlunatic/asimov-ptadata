"""The low-frequency noise basis, checked against the exact power-law process."""

import unittest

import numpy as np

from asimov_ptadata.noise_basis import N_EXTRA, bin_widths, fourier_matrix, low_frequency_grid


def _cubic_information(covariance, s, white):
    return s @ np.linalg.solve(covariance + white * np.eye(len(s)), s)


class TestGrid(unittest.TestCase):
    def test_bins_are_contiguous_and_end_on_the_harmonics(self):
        centres, widths = low_frequency_grid(120)
        self.assertEqual(len(centres), 120 + N_EXTRA)
        self.assertEqual(N_EXTRA, 17)
        self.assertTrue(np.all(np.diff(centres) > 0))
        np.testing.assert_allclose(widths.sum(), 120.5 - 0.03)
        np.testing.assert_allclose(centres[-117:], np.arange(4, 121))

    def test_a_shorter_process_shares_the_leading_frequencies(self):
        np.testing.assert_array_equal(low_frequency_grid(14)[0], low_frequency_grid(120)[0][: 14 + N_EXTRA])

    def test_widths_are_recovered_from_the_frequencies(self):
        t = np.sort(np.random.default_rng(0).uniform(0, 3.0e8, 50))
        _, f = fourier_matrix(t, 20)
        np.testing.assert_allclose(bin_widths(f)[::2], low_frequency_grid(20)[1] / (t.max() - t.min()))

    def test_too_few_components_is_an_error(self):
        with self.assertRaises(ValueError):
            low_frequency_grid(3)


class TestAgainstExactProcess(unittest.TestCase):
    """Information on a cubic, with the quadratic marginalised, against direct integration."""

    @classmethod
    def setUpClass(cls):
        n = 160
        rng = np.random.default_rng(1)
        cls.t = np.sort(np.concatenate([[0.0, 1.0], rng.uniform(0, 1, n - 2)]))
        cls.Q = np.linalg.qr(np.vander(cls.t - cls.t.mean(), 3), mode="complete")[0][:, 3:]
        cls.s = cls.Q.T @ (cls.t - cls.t.mean()) ** 3
        cls.n = n

    def _cov(self, f, weight):
        c = self.Q.T @ np.cos(2 * np.pi * np.outer(self.t, f))
        s = self.Q.T @ np.sin(2 * np.pi * np.outer(self.t, f))
        return (c * weight) @ c.T + (s * weight) @ s.T

    def test_close_to_exact(self):
        low = np.geomspace(1e-4, 0.5, 400)
        high = np.linspace(0.5, 80.5, 6001)
        f = np.concatenate([np.sqrt(low[1:] * low[:-1]), 0.5 * (high[1:] + high[:-1])])
        df = np.concatenate([np.diff(low), np.diff(high)])
        centres, widths = low_frequency_grid(80)
        for gamma in (1.5, 3.0, 13 / 3, 5.0, 6.0):
            exact = sum(
                self._cov(f[i : i + 2000], (df * f**-gamma)[i : i + 2000]) for i in range(0, len(f), 2000)
            )
            for crossover in (3.0, 10.0):  # frequency where red noise meets white
                white = crossover**-gamma * self.n / 2
                ratio = _cubic_information(self._cov(centres, widths * centres**-gamma), self.s, white)
                ratio /= _cubic_information(exact, self.s, white)
                with self.subTest(gamma=gamma, crossover=crossover):
                    # shallow spectra keep an error from the k / T spacing above 3.5 / T
                    self.assertLess(abs(ratio - 1), 0.10 if gamma < 3 else 0.07)


class TestEnterpriseModel(unittest.TestCase):
    """Same parameter names as the k/T model, on the longer basis."""

    @classmethod
    def setUpClass(cls):
        try:
            import enterprise  # noqa: F401
        except ImportError:  # pragma: no cover - the noise extra isn't installed
            raise unittest.SkipTest("enterprise not installed")

    def test_names_columns_and_variances(self):
        import shutil
        import tempfile
        from pathlib import Path

        from asimov_ptadata.noise_fit import _build_pta
        from tests.test_noise_fit_pta import _make_two_backend_fixture

        workdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, workdir)
        par, tim = _make_two_backend_fixture(workdir)[:2]
        kwargs = dict(red_noise_components=10, dm_noise_components=10, use_ecorr=False)
        _, plain = _build_pta(par, [tim], **kwargs)
        psr, long = _build_pta(par, [tim], low_frequency=True, **kwargs)
        self.assertEqual(plain.param_names, long.param_names)
        params = {n: (1.0 if n.endswith("efac") else -7.0 if "equad" in n else 3.0 if n.endswith("gamma") else -14.0)
                  for n in long.param_names}
        extra = long.get_basis(params)[0].shape[1] - plain.get_basis(params)[0].shape[1]
        self.assertEqual(extra, 2 * 2 * N_EXTRA)
        phi = long.get_phi(params)[0]
        span = psr.toas.max() - psr.toas.min()
        centres, widths = low_frequency_grid(10)
        fyr = 1.0 / (365.25 * 86400.0)
        expected = 1e-28 / (12 * np.pi**2) * fyr**0 * (centres / span) ** -3.0 * widths / span
        for value in (expected[0], expected[-1]):
            self.assertTrue(np.any(np.isclose(phi, value, rtol=1e-8, atol=0)), value)
        self.assertTrue(np.isfinite(long.get_lnlikelihood(params)))


if __name__ == "__main__":
    unittest.main()
