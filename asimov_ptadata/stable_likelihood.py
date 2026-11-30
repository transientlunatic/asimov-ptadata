"""A single-pulsar likelihood, with fixed white noise, which stays accurate on slow noise bases.

``enterprise`` factorises ``T^T N^-1 T + phi^-1``. Noise columns slower than the
data span (:mod:`asimov_ptadata.noise_basis`) are almost entirely timing model,
and almost equal to each other once it is removed, so for loud, steep noise that
matrix is singular to rounding error. On IPTA DR2's J1713+0747 this happens at
noise values the data favour, where ``enterprise`` returns ``-inf``.

:class:`FixedWhiteLikelihood` instead projects the fixed columns (timing model
and ECORR) out of the whitened data by QR, never forming the large Gram matrix,
and factorises ``1 + D G D`` (``D = sqrt(phi)``) for the noise columns which
remain.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

#: Floor on a column's prior variance (s^2), keeping ``sqrt`` and products finite.
PHI_FLOOR = 1e-50


class FixedWhiteLikelihood:
    """``ln L`` of a one-pulsar ``enterprise`` PTA whose white noise does not change.

    Calling it with a full parameter vector gives ``enterprise``'s log
    likelihood up to an additive constant (the normalisation of the flat timing
    model).

    Parameters
    ----------
    pta : enterprise.signals.signal_base.PTA
        A PTA of exactly one pulsar.
    x0 : array_like
        A full parameter vector, supplying the values which stay fixed.
    varying : sequence of int
        Indices of the parameters which may differ from ``x0`` in later calls
        (power-law noise and deterministic delays, never white noise).
    """

    def __init__(self, pta, x0, varying):
        if len(pta._signalcollections) != 1:
            raise ValueError("FixedWhiteLikelihood handles exactly one pulsar")
        self.pta = pta
        self.x0 = np.array(x0, dtype=float)
        self.fixed = np.setdiff1d(np.arange(self.x0.size), np.asarray(varying, dtype=int))

        sc = pta._signalcollections[0]
        params = pta.map_params(self.x0)
        T = np.asarray(sc.get_basis(params), dtype=float)
        timing = [s for s in sc._signals if s.signal_id.startswith("linear_timing_model")]
        if not timing:
            raise ValueError("the PTA has no linear timing model")
        is_timing = np.zeros(T.shape[1], dtype=bool)
        for signal in timing:
            is_timing[np.asarray(sc._idx[signal])] = True
        self.noise_columns = np.flatnonzero(~is_timing)

        ndiag = sc.get_ndiag(params)
        if hasattr(ndiag, "_jvec"):  # ECORR as a kernel: one column per epoch
            white = np.asarray(ndiag._nvec, dtype=float)
            jvec = np.asarray(ndiag._jvec, dtype=float)
            epochs = np.zeros((white.size, len(ndiag._idxs)))
            for k, indices in enumerate(ndiag._idxs):
                epochs[np.asarray(indices, dtype=int), k] = np.sqrt(jvec[k])
        else:
            white = np.asarray(ndiag, dtype=float)
            epochs = np.zeros((white.size, 0))

        self._weight = 1.0 / np.sqrt(white)
        n_toa, n_timing, n_epoch = white.size, int(is_timing.sum()), epochs.shape[1]

        # Augmented least squares: unit rows below the data carry the ECORR
        # priors; the timing model has none (flat).
        fixed = np.zeros((n_toa + n_epoch, n_timing + n_epoch))
        fixed[:n_toa, :n_timing] = T[:, is_timing] * self._weight[:, None]
        fixed[:n_toa, n_timing:] = epochs * self._weight[:, None]
        fixed[n_toa + np.arange(n_epoch), n_timing + np.arange(n_epoch)] = 1.0
        norm = np.linalg.norm(fixed, axis=0)
        fixed /= norm
        self._Q, R = np.linalg.qr(fixed)

        noise = np.zeros((n_toa + n_epoch, self.noise_columns.size))
        noise[:n_toa] = T[:, self.noise_columns] * self._weight[:, None]
        self._noise = self._project(noise)
        self._root = np.linalg.qr(self._noise, mode="r")
        self._G = self._root.T @ self._root

        self._constant = float(
            np.sum(np.log(white)) + 2.0 * np.sum(np.log(np.abs(np.diag(R)))) + 2.0 * np.sum(np.log(norm))
        )
        self._delay_key = None

    def _project(self, y):
        """``y`` less its part in the span of the fixed columns (applied twice, for accuracy)."""
        for _ in range(2):
            y = y - self._Q @ (self._Q.T @ y)
        return y

    def _residual_terms(self, params):
        delay = self.pta.get_delay(params)[0]
        residuals = np.asarray(self.pta.get_residuals()[0], dtype=float)
        if delay is not None:
            residuals = residuals - np.asarray(delay, dtype=float)
        key = residuals.tobytes()
        if key != self._delay_key:
            augmented = np.zeros(self._Q.shape[0])
            augmented[: residuals.size] = residuals * self._weight
            projected = self._project(augmented)
            self._Tr = self._noise.T @ projected
            self._rr = float(projected @ projected)
            self._delay_key = key
        return self._Tr, self._rr

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        if not np.array_equal(x[self.fixed], self.x0[self.fixed]):
            raise ValueError("a parameter which was declared fixed has changed")
        params = self.pta.map_params(x)
        Tr, rr = self._residual_terms(params)
        phi = np.asarray(self.pta._signalcollections[0].get_phi(params), dtype=float)[self.noise_columns]
        d = np.sqrt(np.maximum(phi, PHI_FLOOR))
        H = self._G * d[:, None] * d[None, :]
        H[np.diag_indices_from(H)] += 1.0
        try:
            chol = cho_factor(H, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            # beyond double precision for the product: factorise its square root
            chol = (np.linalg.qr(np.vstack([self._root * d[None, :], np.eye(d.size)]), mode="r"), False)
        u = d * Tr
        chi2 = rr - float(u @ cho_solve(chol, u, check_finite=False))
        logdet = self._constant + 2.0 * float(np.sum(np.log(np.abs(np.diag(chol[0])))))
        return -0.5 * (chi2 + logdet)
