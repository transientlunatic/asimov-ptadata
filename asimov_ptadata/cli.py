"""Command-line interface for ptadata: fetch and reduce pulsar timing array data."""

import dataclasses
from pathlib import Path

import click
import yaml

from . import fetch as fetch_
from . import gwb_fit as gwb_fit_
from . import noise_fit as noise_fit_
from . import reduce as reduce_
from . import sources


def _echo_paths(manifest):
    plain = {}
    for key, value in manifest.items():
        plain[key] = [str(v) for v in value] if isinstance(value, list) else str(value)
    click.echo(yaml.safe_dump(plain, sort_keys=False))


def _resolve_release_root(release_root, release_name, cache_dir):
    if bool(release_root) == bool(release_name):
        raise click.UsageError("Pass exactly one of --release or --release-name")
    if release_name:
        return sources.resolve_release(release_name, cache_dir)
    return release_root


@click.group()
def main():
    """ptadata: fetch and reduce pulsar timing array data."""


@main.command()
@click.option("--pulsar", required=True, help="Pulsar name, e.g. J1713+0747")
@click.option(
    "--release", "release_root",
    type=click.Path(exists=True, file_okay=False),
    help="Path to a pinned local data-release checkout",
)
@click.option(
    "--release-name", type=click.Choice(sorted(sources.RELEASES)),
    help="Name of a known release to clone automatically, as an alternative to --release",
)
@click.option(
    "--cache-dir", type=click.Path(file_okay=False), default="./ptadata-cache", show_default=True,
    help="Where cloned releases are cached when using --release-name",
)
@click.option("--outdir", required=True, type=click.Path(file_okay=False), help="Directory to stage files into")
def fetch(pulsar, release_root, release_name, cache_dir, outdir):
    """Locate and stage a pulsar's par/tim/clock files from a data release."""
    release_root = _resolve_release_root(release_root, release_name, cache_dir)
    manifest = fetch_.fetch_pulsar(pulsar, release_root, outdir)
    _echo_paths(manifest)


@main.command()
@click.option("--par", "par_file", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--tim", "tim_files", required=True, multiple=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--outdir", required=True, type=click.Path(file_okay=False))
@click.option("--sigma-threshold", default=5.0, show_default=True)
@click.option(
    "--clip/--no-clip", default=True, show_default=True,
    help="Clip pre-fit residual outliers at --sigma-threshold (see the README's 'Outlier clipping').",
)
@click.option("--refit/--no-refit", default=True, show_default=True)
@click.option("--ephem", default=None)
@click.option("--bipm-version", default=None)
def reduce(par_file, tim_files, outdir, sigma_threshold, clip, refit, ephem, bipm_version):
    """Validate and reduce TOAs for a single pulsar, writing cleaned data and a QC report."""
    report = reduce_.reduce_pulsar(
        par_file, list(tim_files), outdir,
        sigma_threshold=sigma_threshold if clip else None, do_refit=refit,
        ephem=ephem, bipm_version=bipm_version,
    )
    click.echo(yaml.safe_dump(report.__dict__, sort_keys=False))
    if report.status != "pass":
        raise SystemExit(1)


@main.command()
@click.option("--settings", "settings_file", required=True, type=click.Path(exists=True, dir_okay=False))
def run(settings_file):
    """Fetch and reduce in one step, driven by a settings file (used by the Asimov plugin)."""
    with open(settings_file) as f:
        settings = yaml.safe_load(f)

    pulsar = settings["pulsar"]
    rundir = Path(settings["rundir"])
    reduction = settings.get("reduction", {})
    release = settings["release"]

    if "name" in release:
        release_root = sources.resolve_release(release["name"], rundir / "release-cache")
    else:
        release_root = release["root"]

    staged = fetch_.fetch_pulsar(pulsar, release_root, rundir / "staged")
    report = reduce_.reduce_pulsar(
        staged["par"], staged["tim"], rundir / "reduced",
        sigma_threshold=reduction.get("sigma threshold", 5.0) if reduction.get("clip outliers", True) else None,
        do_refit=reduction.get("refit", True),
        ephem=settings.get("ephemeris"),
        bipm_version=settings.get("bipm version"),
        extra_notes=fetch_.normalisation_notes(staged["tim normalisation"]),
    )
    click.echo(f"ptadata run complete for {pulsar}: status={report.status}")
    if report.status != "pass":
        raise SystemExit(1)


@main.command("noise-fit")
@click.option("--par", "par_file", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--tim", "tim_files", required=True, multiple=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--outdir", required=True, type=click.Path(file_okay=False))
@click.option("--niter", default=6000, show_default=True)
@click.option("--burn", default=1000, show_default=True)
@click.option("--red-noise-components", default=10, show_default=True)
@click.option("--dm-noise-components", default=10, show_default=True)
@click.option("--ecorr/--no-ecorr", "use_ecorr", default=True, show_default=True)
@click.option("--dm-noise/--no-dm-noise", "use_dm_noise", default=True, show_default=True)
@click.option(
    "--two-stage/--one-stage", default=True, show_default=True,
    help="Re-sample red/DM noise with the white noise fixed at its stage-1 posterior means.",
)
@click.option("--stage2-niter", default=None, type=int, help="Stage-2 iterations (default: --niter).")
@click.option("--optimise-start/--prior-start", default=True, show_default=True)
@click.option("--min-ess", default=200.0, show_default=True)
@click.option("--max-split-shift", default=0.3, show_default=True)
@click.option(
    "--white-noise", type=click.Choice(["map", "par", "sample"]), default="map", show_default=True,
    help="Fix white noise at its MAP (map) or the par file's TempoNest values (par), or sample it (sample).",
)
def noise_fit(
    par_file, tim_files, outdir, niter, burn, red_noise_components, dm_noise_components, use_ecorr, use_dm_noise,
    two_stage, stage2_niter, optimise_start, min_ess, max_split_shift, white_noise,
):
    """Run a single-pulsar Bayesian noise fit (enterprise + PINT + PTMCMCSampler)."""
    report = noise_fit_.run_noise_fit(
        par_file, list(tim_files), outdir,
        niter=niter, burn=burn,
        red_noise_components=red_noise_components,
        dm_noise_components=dm_noise_components,
        use_ecorr=use_ecorr,
        use_dm_noise=use_dm_noise,
        two_stage=two_stage,
        stage2_niter=stage2_niter,
        optimise_start=optimise_start,
        min_ess=min_ess,
        max_split_shift=max_split_shift,
        white_noise=white_noise,
    )
    click.echo(yaml.safe_dump(dataclasses.asdict(report), sort_keys=False))
    if report.status != "complete":
        raise SystemExit(1)


@main.command("noise-run")
@click.option("--settings", "settings_file", required=True, type=click.Path(exists=True, dir_okay=False))
def noise_run(settings_file):
    """Run noise fits for every subject in a settings file (used by the ptadata-noise Asimov pipeline)."""
    with open(settings_file) as f:
        settings = yaml.safe_load(f)

    rundir = Path(settings["rundir"])
    sampler = settings.get("sampler", {})

    failures = []
    for subject in settings["subjects"]:
        outdir = rundir / "noise" / subject["name"]
        report = noise_fit_.run_noise_fit(
            subject["par"], subject["tim"], outdir,
            niter=sampler.get("niter", 6000),
            burn=sampler.get("burn", 1000),
            red_noise_components=sampler.get("red noise components", 10),
            dm_noise_components=sampler.get("dm noise components", 10),
            use_ecorr=sampler.get("ecorr", True),
            use_dm_noise=sampler.get("dm noise", True),
            two_stage=sampler.get("two stage", True),
            stage2_niter=sampler.get("stage 2 niter"),
            optimise_start=sampler.get("optimise start", True),
            min_ess=sampler.get("min ess", 200),
            max_split_shift=sampler.get("max split shift", 0.3),
            white_noise=sampler.get("white noise", "map"),
            dm_dips=[tuple(w) for w in sampler.get("dm dips", []) or []],
            low_frequency=sampler.get("low frequency", False),
        )
        click.echo(f"noise-run complete for {subject['name']}: status={report.status}")
        if report.status != "complete":
            failures.append(subject["name"])

    if failures:
        raise SystemExit(1)


@main.command("gwb-fit")
@click.option(
    "--pulsars", "pulsars_file", required=True, type=click.Path(exists=True, dir_okay=False),
    help=(
        "YAML file listing pulsars for the joint fit: a list of mappings with "
        "name, par, tim, and noise_params (a dict of every fixed non-timing-model "
        "noise parameter for that pulsar, keyed by its unprefixed name) - see "
        "asimov_ptadata.gwb_fit._build_joint_pta."
    ),
)
@click.option("--outdir", required=True, type=click.Path(file_okay=False))
@click.option("--niter", default=6000, show_default=True)
@click.option("--burn", default=1000, show_default=True)
@click.option("--red-noise-components", default=10, show_default=True)
@click.option("--dm-noise-components", default=10, show_default=True)
@click.option("--gwb-components", default=10, show_default=True)
@click.option(
    "--gwb-gamma", default=13 / 3, show_default=True, type=float,
    help="Fixed common-process spectral index (13/3 for a GW-driven SMBHB background).",
)
@click.option("--sample-gwb-gamma", is_flag=True, help="Sample the spectral index instead of fixing it.")
def gwb_fit(
    pulsars_file, outdir, niter, burn, red_noise_components, dm_noise_components, gwb_components, gwb_gamma,
    sample_gwb_gamma,
):
    """Run a real, joint array-wide GWB search (fixed noise, enterprise + PINT + PTMCMCSampler)."""
    with open(pulsars_file) as f:
        pulsars = yaml.safe_load(f)
    report = gwb_fit_.run_gwb_fit(
        pulsars, outdir,
        niter=niter, burn=burn,
        red_noise_components=red_noise_components,
        dm_noise_components=dm_noise_components,
        gwb_components=gwb_components,
        gwb_gamma=None if sample_gwb_gamma else gwb_gamma,
    )
    click.echo(yaml.safe_dump(dataclasses.asdict(report), sort_keys=False))
    if report.status != "complete":
        raise SystemExit(1)


@main.command("gwb-run")
@click.option("--settings", "settings_file", required=True, type=click.Path(exists=True, dir_okay=False))
def gwb_run(settings_file):
    """Run the joint GWB search for every subject in a settings file (used by the ptadata-gwb Asimov pipeline)."""
    with open(settings_file) as f:
        settings = yaml.safe_load(f)

    rundir = Path(settings["rundir"])
    sampler = settings.get("sampler", {})
    outdir = rundir / "gwb"

    report = gwb_fit_.run_gwb_fit(
        settings["pulsars"], outdir,
        niter=sampler.get("niter", 6000),
        burn=sampler.get("burn", 1000),
        red_noise_components=sampler.get("red noise components", 10),
        dm_noise_components=sampler.get("dm noise components", 10),
        gwb_components=sampler.get("gwb components", 10),
        gwb_gamma=sampler.get("gwb gamma"),
        vary_pulsar_noise=sampler.get("vary pulsar noise", False),
        orf=sampler.get("orf", "hd"),
        low_frequency=sampler.get("low frequency", False),
    )
    click.echo(f"gwb-run complete: status={report.status}")
    if report.status != "complete":
        raise SystemExit(1)


@main.command("list-releases")
def list_releases():
    """List known PTA data releases that can be fetched by name."""
    for name, spec in sorted(sources.RELEASES.items()):
        click.echo(f"{name}: {spec['url']} (ref: {spec['ref']})")
