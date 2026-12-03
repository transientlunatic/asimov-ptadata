"""Observatory definitions where PINT and tempo2 disagree.

IPTA DR2's 1984-92 Arecibo TOAs (J1857+0943 and J1939+2134) have the site code
``aoutc``. tempo2 defines it as a site of its own whose times are already UTC
(``observatory/oldcodes.dat``: ``ARECIBO aoutc UTC``), so no observatory clock
correction applies. PINT instead lists ``aoutc`` as an alias of ``arecibo`` and
applies ``time_ao.dat`` to these TOAs, which moves them by up to 47 ms: the
residuals differ from tempo2's by up to ~800 us and no noise model can fit them.

Call :func:`register_tempo2_sites` before loading any TOAs.
"""

#: tempo2's ITRF position for ``aoutc``, metres.
AOUTC_ITRF_M = (2390490.0, -5564764.0, 1994727.0)


def register_tempo2_sites():
    """Make PINT treat ``aoutc`` as tempo2 does. Safe to call repeatedly."""
    from pint.observatory import get_observatory
    from pint.observatory.topo_obs import TopoObs

    # Load PINT's own sites first, so that loading them later cannot replace ours.
    get_observatory("arecibo")
    TopoObs(
        "aoutc",
        itrf_xyz=list(AOUTC_ITRF_M),
        clock_file="",
        apply_gps2utc=False,
        origin="asimov_ptadata.sites: tempo2's aoutc (already UTC)",
        overwrite=True,
    )
