"""Real ``enterprise`` PTA-construction tests for ``asimov_ptadata.noise_fit``.

Unlike ``tests/test_noise.py`` (which deliberately keeps the real
enterprise/PINT/PTMCMCSampler fit out of the hermetic pytest suite - see that
module's docstring - and only exercises the Asimov plumbing around it), this
module builds a *real* ``enterprise`` PTA from synthetic PINT TOAs and checks
the actual signal model: per-backend white noise (+ ECORR), red noise, and
DM noise. It stops short of running PTMCMCSampler itself (that's what
``scripts/noise_fit_smoketest.py`` is for) since a single ``get_lnlikelihood``
call is enough to prove the model is well-formed, and running the full
sampler here would make an already fit-heavy test slower for no extra
coverage.

Real network dependency
-------------------------
Building a real ``enterprise.pulsar.Pulsar`` from PINT TOAs resolves a
solar-system ephemeris (DE421) over the network the first time it's needed
(the same dependency ``ptadata reduce`` and the ``scripts/*_smoketest.py``
scripts already carry) - this is unavoidable for a *real* PTA, which is the
whole point of this module (as opposed to ``test_noise.py``'s mocked
plumbing tests). If that resolution fails outright (e.g. a fully airgapped
CI runner), ``setUpModule`` skips the whole module rather than failing it.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

import astropy.units as u
import numpy as np
import pint.config
import pint.models
import pint.simulation
import pint.toa

from asimov_ptadata.noise_fit import _build_pta


def setUpModule():
    try:
        import enterprise  # noqa: F401
    except ImportError:  # pragma: no cover - the noise extra isn't installed
        raise unittest.SkipTest("enterprise not installed (pip install asimov-ptadata[noise])")
    # Through PINT's own loader, which is what the PTA uses: it falls back to
    # JPL's a_old_versions/ mirror. astropy's solar_system_ephemeris URL for
    # DE421 now returns 404, which silently skipped this whole module.
    import pint.solar_system_ephemerides as sse

    try:
        sse.load_kernel("de421")
    except Exception as exc:  # pragma: no cover - depends on network access
        raise unittest.SkipTest(f"de421 solar-system ephemeris not resolvable: {exc!r}")


def _make_two_backend_fixture(workdir):
    """
    Build a small synthetic pulsar with TOAs from two distinct fake
    backends (via ``pint.simulation.make_fake_toas_uniform`` + tim-file
    ``-fe``/``-be``/``-f`` flags, merged with ``pint.toa.merge_TOAs``), and
    write its ``.par``/``.tim`` to ``workdir``. Modelled directly on PINT's
    own bundled ``NGC6440E`` example (as every other fixture in this repo's
    tests uses), rather than a from-scratch model, to keep this a real,
    fittable timing model.

    Returns
    -------
    (par_path, tim_path)
    """
    model = pint.models.get_model(pint.config.examplefile("NGC6440E.par"))

    # 430_ASP is sub-banded (two frequencies per observation, like
    # NANOGrav's data), so it has ECORR epochs; Lwide_PUPPI has one TOA per
    # observation, so it doesn't.
    toas_a = pint.simulation.make_fake_toas_uniform(
        55000, 55500, 30, model, freq=np.array([1400, 1500]) * u.MHz, obs="gbt", error=1 * u.us,
        multi_freqs_in_epoch=True, flags={"fe": "430", "be": "ASP", "f": "430_ASP"},
    )
    toas_b = pint.simulation.make_fake_toas_uniform(
        55500, 56000, 30, model, freq=800 * u.MHz, obs="gbt", error=1 * u.us,
        flags={"fe": "L-wide", "be": "PUPPI", "f": "Lwide_PUPPI"},
    )
    toas = pint.toa.merge_TOAs([toas_a, toas_b])

    par_path = workdir / "1748-2021E.par"
    tim_path = workdir / "1748-2021E.tim"
    model.write_parfile(par_path)
    toas.write_TOA_file(tim_path, format="tempo2")
    return par_path, tim_path


class BuildPTATests(unittest.TestCase):
    """Real-PTA tests for ``asimov_ptadata.noise_fit._build_pta``."""

    @classmethod
    def setUpClass(cls):
        cls.workdir = Path(tempfile.mkdtemp(prefix="ptadata-noise-fit-pta-test-"))
        cls.par_path, cls.tim_path = _make_two_backend_fixture(cls.workdir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.workdir, ignore_errors=True)

    def _assert_finite_likelihood(self, pta):
        x0 = np.hstack([p.sample() for p in pta.params]) if pta.params else np.array([])
        # A handful of draws: enterprise's own log-uniform priors have
        # measure-zero unsampled edges, but a single unlucky draw could
        # still occasionally land somewhere with a genuinely non-finite
        # (rather than merely small) likelihood/prior; a few independent
        # draws makes this robust without weakening what's being checked.
        for _ in range(5):
            lnlike = pta.get_lnlikelihood(x0)
            lnprior = pta.get_lnprior(x0)
            self.assertTrue(np.isfinite(lnlike), f"non-finite lnlikelihood: {lnlike}")
            self.assertTrue(np.isfinite(lnprior), f"non-finite lnprior: {lnprior}")
            x0 = np.hstack([p.sample() for p in pta.params]) if pta.params else np.array([])

    def test_default_model_has_per_backend_ecorr_and_dm_noise_params(self):
        psr, pta = _build_pta(self.par_path, [self.tim_path], red_noise_components=5, dm_noise_components=5)

        names = set(pta.param_names)
        prefix = "1748-2021E_"

        for backend in ("430_ASP", "Lwide_PUPPI"):
            for suffix in ("efac", "log10_t2equad"):
                self.assertIn(f"{prefix}{backend}_{suffix}", names)
        # ECORR only where there are multi-TOA epochs.
        self.assertIn(f"{prefix}430_ASP_log10_ecorr", names)
        self.assertNotIn(f"{prefix}Lwide_PUPPI_log10_ecorr", names)

        self.assertIn(f"{prefix}red_noise_gamma", names)
        self.assertIn(f"{prefix}red_noise_log10_A", names)
        self.assertIn(f"{prefix}dm_gp_gamma", names)
        self.assertIn(f"{prefix}dm_gp_log10_A", names)

        # Timing-model parameters are marginalised, not sampled - they must
        # not show up as free PTA parameters at all.
        self.assertFalse(any("linear_timing_model" in name for name in names))

        self._assert_finite_likelihood(pta)

    def test_pulsar_without_ecorr_epochs_gets_no_ecorr(self):
        # One TOA per observation everywhere: an ECORR signal would have an
        # empty selection, which enterprise can't evaluate, so it's omitted.
        model = pint.models.get_model(pint.config.examplefile("NGC6440E.par"))
        toas = pint.simulation.make_fake_toas_uniform(
            55000, 56000, 40, model, freq=1400 * u.MHz, obs="gbt", error=1 * u.us,
            flags={"fe": "L-wide", "be": "PUPPI", "f": "Lwide_PUPPI"},
        )
        tim_path = self.workdir / "no-epochs.tim"
        toas.write_TOA_file(tim_path, format="tempo2")

        _, pta = _build_pta(self.par_path, [tim_path], red_noise_components=5, dm_noise_components=5)

        self.assertFalse(any(name.endswith("log10_ecorr") for name in pta.param_names))
        self._assert_finite_likelihood(pta)

    def test_dm_dip_adds_a_deterministic_nu2_exponential_dip(self):
        psr, pta = _build_pta(
            self.par_path, [self.tim_path], red_noise_components=5, dm_noise_components=5,
            dm_dips=[(55200.0, 55400.0)],
        )
        prefix = "1748-2021E_dmexp_1_"
        for name in ("log10_Amp", "t0", "log10_tau"):
            self.assertIn(prefix + name, pta.param_names)
        self._assert_finite_likelihood(pta)

        params = {p.name: p.sample() for p in pta.params}
        params.update({prefix + "log10_Amp": -6.0, prefix + "t0": 55300.0, prefix + "log10_tau": 1.5})
        delay = pta.get_delay(params)[0]
        mjd = psr.toas / 86400.0
        before, after = mjd < 55300.0, mjd >= 55300.0
        self.assertTrue(np.all(delay[before] == 0))
        self.assertTrue(np.all(delay[after] < 0))
        # nu^-2 at fixed epoch-offset: scaled delay depends only on time.
        scaled = delay[after] * (psr.freqs[after] / 1400.0) ** 2
        expected = -1e-6 * np.exp(-(psr.toas[after] - 55300.0 * 86400.0) / (10**1.5 * 86400.0))
        np.testing.assert_allclose(scaled, expected, rtol=1e-9)

    def test_use_ecorr_false_omits_ecorr_params(self):
        psr, pta = _build_pta(
            self.par_path, [self.tim_path],
            red_noise_components=5, dm_noise_components=5, use_ecorr=False,
        )
        names = set(pta.param_names)
        self.assertFalse(any("log10_ecorr" in name for name in names))
        self._assert_finite_likelihood(pta)

    def test_use_dm_noise_false_omits_dm_params(self):
        psr, pta = _build_pta(
            self.par_path, [self.tim_path],
            red_noise_components=5, dm_noise_components=5, use_dm_noise=False,
        )
        names = set(pta.param_names)
        self.assertFalse(any("dm_gp" in name for name in names))
        self._assert_finite_likelihood(pta)


class RunNoiseFitTests(unittest.TestCase):
    """Short real end-to-end runs of ``run_noise_fit`` in both white-noise
    modes (too short to converge - this checks the plumbing, not the
    statistics)."""

    @classmethod
    def setUpClass(cls):
        cls.workdir = Path(tempfile.mkdtemp(prefix="ptadata-run-noise-fit-test-"))
        cls.par_path, cls.tim_path = _make_two_backend_fixture(cls.workdir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.workdir, ignore_errors=True)

    def _run(self, white_noise):
        from asimov_ptadata.noise_fit import run_noise_fit

        outdir = self.workdir / white_noise
        report = run_noise_fit(
            self.par_path, [self.tim_path], outdir, niter=300, burn=100, stage2_niter=300,
            red_noise_components=5, dm_noise_components=5, seed=1, white_noise=white_noise,
        )
        self.assertEqual(report.status, "complete", report.notes)
        return report, outdir

    def test_map_mode_fixes_white_noise_and_samples_red_dm_only(self):
        report, outdir = self._run("map")
        self.assertEqual(report.convergence["white noise"], "map")
        self.assertNotIn("stage 1 lnlikelihood split_shift", report.convergence)
        self.assertFalse((outdir / "chain").exists())
        self.assertTrue((outdir / "chain_stage2" / "chain_1.txt").exists())
        self.assertEqual(
            set(report.convergence["parameters"]),
            {n for n in report.param_names if not n.endswith(("_efac", "_log10_t2equad", "_log10_ecorr"))},
        )
        self.assertTrue(any("MAP" in n for n in report.notes))

    def test_par_mode_fixes_white_noise_at_the_par_files_tempo_nest_values(self):
        import shutil as _shutil

        from asimov_ptadata.noise_fit import run_noise_fit

        par = self.workdir / "with-tn.par"
        _shutil.copy(self.par_path, par)
        with open(par, "a") as f:
            f.write("TNEF -group 430_ASP 1.2\nTNEQ -group 430_ASP -6.5\nTNECORR -group 430_ASP 0.5\n")
        outdir = self.workdir / "par"
        report = run_noise_fit(
            par, [self.tim_path], outdir, niter=300, burn=100, stage2_niter=300,
            red_noise_components=5, dm_noise_components=5, seed=1, white_noise="par",
        )
        self.assertEqual(report.status, "complete", report.notes)
        values = dict(zip(report.param_names, report.posterior_means))
        self.assertAlmostEqual(values["1748-2021E_430_ASP_efac"], 1.2)
        self.assertAlmostEqual(values["1748-2021E_430_ASP_log10_tnequad"], -6.5)
        self.assertAlmostEqual(values["1748-2021E_430_ASP_log10_ecorr"], np.log10(0.5e-6))
        # Lwide_PUPPI has no TN values in the par file: MAP for those.
        self.assertIn("1748-2021E_Lwide_PUPPI_efac", values)
        self.assertTrue(any("TempoNest" in n and "Lwide_PUPPI" in n for n in report.notes))
        # ECORR only where the par file has TNECORR - never a MAP fallback.
        self.assertFalse(any("MAP for" in n and "ecorr" in n for n in report.notes), report.notes)

    def test_par_mode_keeps_published_values_outside_the_sampling_priors(self):
        import shutil as _shutil

        from asimov_ptadata.noise_fit import run_noise_fit

        par = self.workdir / "with-large-tn.par"
        _shutil.copy(self.par_path, par)
        with open(par, "a") as f:
            # EFAC above its (0.1, 5) prior and EQUAD above its (-10, -5) prior,
            # as IPTA DR2 par files have.
            f.write("TNEF -group 430_ASP 15.7\nTNEQ -group 430_ASP -4.7\n")
        outdir = self.workdir / "par-large"
        report = run_noise_fit(
            par, [self.tim_path], outdir, niter=300, burn=100, stage2_niter=300,
            red_noise_components=5, dm_noise_components=5, seed=1, white_noise="par",
        )
        self.assertEqual(report.status, "complete", report.notes)
        values = dict(zip(report.param_names, report.posterior_means))
        self.assertAlmostEqual(values["1748-2021E_430_ASP_efac"], 15.7)
        self.assertAlmostEqual(values["1748-2021E_430_ASP_log10_tnequad"], -4.7)
        self.assertTrue(any("outside the sampling priors" in n for n in report.notes), report.notes)
        # the red/DM chain must still move: a prior over the fixed white noise
        # would reject every proposal
        self.assertGreater(report.acceptance_fraction, 0.05)

    def test_sample_mode_runs_both_stages(self):
        report, outdir = self._run("sample")
        self.assertEqual(report.convergence["white noise"], "sample")
        self.assertIn("stage 1 lnlikelihood split_shift", report.convergence)
        self.assertTrue((outdir / "chain" / "chain_1.txt").exists())
        self.assertTrue((outdir / "chain_stage2" / "chain_1.txt").exists())


if __name__ == "__main__":
    unittest.main()
