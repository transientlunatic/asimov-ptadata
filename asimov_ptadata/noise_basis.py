"""A Fourier basis for power-law noise which includes periods longer than the data span.

The usual basis has frequencies ``k / T`` for ``k = 1 .. N``. Anything slower
than the span is left out, and the spacing ``1 / T`` is too coarse to describe
a steep spectrum near its lowest frequencies. Neither matters much for a signal
well above ``1 / T``, but a signal which grows as the cube of time lives exactly
there: against the exact power-law process, ``k / T`` alone overstates the
information on a cubic by factors from 1.1 (spectral index 4.3) to more than 50
(index 6).

:func:`low_frequency_grid` replaces the bins below ``3.5 / T`` with

* 8 logarithmically spaced bins from ``0.03 / T`` to ``0.5 / T``,
* 12 bins of width ``0.25 / T`` from ``0.5 / T`` to ``3.5 / T``,

and keeps ``k / T`` for ``k = 4 .. N``. Each bin is sampled at its centre
(geometric centre for the logarithmic ones). That adds ``N_EXTRA = 17``
frequencies to each process. For spectral indices 1.5 to 6, with red noise
dominating up to ``10 / T``, the information on a cubic is then within 9% of the
exact value (within 6% for indices of 3 or more, or dominance only to ``3 / T``;
see ``tests/test_noise_basis.py``). The largest remaining errors are for shallow
spectra and come from the ``1 / T`` spacing at higher frequencies.
"""

import numpy as np

F_MIN = 0.03        # lowest bin edge, in units of 1/T
N_LOG = 8
LINEAR_TOP = 3.5    # upper edge of the finely spaced bins, in units of 1/T
LINEAR_STEP = 0.25
N_LINEAR = int(round((LINEAR_TOP - 0.5) / LINEAR_STEP))
#: Frequencies added to the ``k / T`` grid (the first three of which are replaced).
N_EXTRA = N_LOG + N_LINEAR - int(LINEAR_TOP - 0.5)
DM_REFERENCE_MHZ = 1400.0


def low_frequency_grid(n_modes):
    """``(centres, widths)`` of the bins, both in units of ``1 / T``.

    ``n_modes`` is the highest harmonic, as for the plain ``k / T`` basis; there
    are ``n_modes + N_EXTRA`` bins.
    """
    n_modes = int(n_modes)
    if n_modes < 4:
        raise ValueError("the low-frequency basis needs at least 4 components")
    log_edges = np.geomspace(F_MIN, 0.5, N_LOG + 1)
    linear_edges = np.linspace(0.5, LINEAR_TOP, N_LINEAR + 1)
    harmonics = np.arange(4, n_modes + 1, dtype=float)
    centres = np.concatenate([
        np.sqrt(log_edges[1:] * log_edges[:-1]),
        0.5 * (linear_edges[1:] + linear_edges[:-1]),
        harmonics,
    ])
    widths = np.concatenate([np.diff(log_edges), np.diff(linear_edges), np.ones_like(harmonics)])
    return centres, widths


def fourier_matrix(toas, n_modes, tspan=None):
    """``(F, f)``: sine and cosine columns, and their frequencies (each repeated)."""
    toas = np.asarray(toas, dtype=float)
    span = float(tspan) if tspan is not None else toas.max() - toas.min()
    f = low_frequency_grid(n_modes)[0] / span
    phase = 2.0 * np.pi * np.outer(toas, f)
    F = np.empty((toas.size, 2 * f.size))
    F[:, 0::2] = np.sin(phase)
    F[:, 1::2] = np.cos(phase)
    return F, np.repeat(f, 2)


def bin_widths(Ffreqs):
    """Frequency width (Hz) belonging to every column of :func:`fourier_matrix`."""
    f = np.asarray(Ffreqs, dtype=float)[::2]
    n_modes = f.size - N_EXTRA
    centres, widths = low_frequency_grid(n_modes)
    inverse_span = f[-1] / centres[-1]
    return np.repeat(widths * inverse_span, 2)


def enterprise_gp(log10_A, gamma, components, name, dm=False):
    """An ``enterprise`` power-law GP signal on this basis.

    ``log10_A`` and ``gamma`` are ``enterprise`` parameters (sampled or
    constant), and ``name`` the signal name, so parameter names are the same as
    for the ``k / T`` basis.
    """
    import scipy.constants as sc

    from enterprise.signals import gp_signals, parameter

    fyr = 1.0 / (365.25 * 86400.0)
    assert sc.Julian_year == 365.25 * 86400.0

    @parameter.function
    def achromatic_basis(toas, nmodes=components):
        return fourier_matrix(toas, nmodes)

    @parameter.function
    def dm_basis(toas, freqs, nmodes=components):
        F, f = fourier_matrix(toas, nmodes)
        return F * ((DM_REFERENCE_MHZ / np.asarray(freqs)) ** 2)[:, None], f

    @parameter.function
    def powerlaw(f, log10_A=-16, gamma=5):
        return (10**log10_A) ** 2 / (12.0 * np.pi**2) * fyr ** (gamma - 3) * f ** (-gamma) * bin_widths(f)

    basis = dm_basis(nmodes=components) if dm else achromatic_basis(nmodes=components)
    return gp_signals.BasisGP(powerlaw(log10_A=log10_A, gamma=gamma), basis, name=name)
