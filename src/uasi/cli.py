"""Top-level CLI entry point: `uasi-toolkit [audit|mimic] <subcommand>`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from . import __version__


@click.group()
@click.version_option(version=__version__, prog_name="uasi-toolkit")
def main() -> None:
    """uasi-toolkit — User-Audio Simulator Index toolkit.

    Two subcommand groups:

    \b
      audit  — measure whether a synthetic-voice user simulator behaves like
               real user audio on a streaming voice agent's front end.
      mimic  — when audit fails, build a better example-conditioned
               simulator from K real reference clips.
    """


# ---------------------------------------------------------------------------
# audit subcommand
# ---------------------------------------------------------------------------

@main.command("audit")
@click.option(
    "--sim", "sim_manifest", required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to a JSON manifest listing the simulator's WAV clips.",
)
@click.option(
    "--reference", type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional real-audio reference manifest. If omitted, auto-downloads "
         "Harper Valley Bank.",
)
@click.option(
    "--out", type=click.Path(dir_okay=False, path_type=Path),
    default=Path("uasi_report.json"),
    help="Write machine-readable JSON report to this path "
         "(default: uasi_report.json).",
)
@click.option(
    "--no-text", is_flag=True, default=False,
    help="Skip the human-readable text report; emit JSON only.",
)
def audit_cmd(sim_manifest: Path, reference: Path | None, out: Path,
              no_text: bool) -> None:
    """Audit a synthetic-voice user simulator against real-audio reference.

    Run:
        uasi audit --sim ./my_simulator/manifest.json

    On a laptop CPU the audit takes roughly 5 minutes for a 50-clip
    simulator audited against a 50-clip reference (Layer-1 signal
    metrics + Layer-2 VAD ensemble + JSON/text report).
    """
    from . import audit_simulator

    if not no_text:
        click.echo(f"uasi-toolkit {__version__}  [audit]")
        click.echo(f"simulator manifest: {sim_manifest}")
        click.echo(f"reference:          {reference or '<auto-download HVB>'}")
        click.echo()

    report = audit_simulator(sim_manifest, reference)

    if not no_text:
        click.echo(report.format_text())
        click.echo()

    out.write_text(json.dumps(report.to_dict(), indent=2))
    click.echo(f"JSON report -> {out}")

    sys.exit(0 if report.is_safe() else 1)


# ---------------------------------------------------------------------------
# mimic subcommand group
# ---------------------------------------------------------------------------

@main.group("mimic")
def mimic_group() -> None:
    """Example-conditioned user-audio simulator."""


@mimic_group.command("extract-profile")
@click.option(
    "--real-ref", "real_ref",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="JSON manifest pointing at K real reference clips (audit schema).",
)
@click.option(
    "--out", "out_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Where to write the profile JSON.",
)
@click.option(
    "--max-clips", type=int, default=None,
    help="Optional cap (for trial runs).",
)
def mimic_extract_profile_cmd(real_ref: Path, out_path: Path,
                              max_clips: int | None) -> None:
    """Extract a signal-characteristics profile from a real-reference manifest."""
    from .mimic.profile_extractor import extract_profile
    profile = extract_profile(real_ref, max_clips=max_clips)
    profile.dump_json(out_path)
    click.echo(f"profile JSON -> {out_path}")


@mimic_group.command("build")
@click.option(
    "--real-ref", "real_ref",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="JSON manifest pointing at K real reference clips.",
)
@click.option(
    "--template",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="JSON manifest pointing at scenario templates.",
)
@click.option(
    "--out", "out_dir",
    type=click.Path(file_okay=False, path_type=Path),
    required=True,
    help="Output directory for generated WAVs + manifest.",
)
def mimic_build_cmd(real_ref: Path, template: Path, out_dir: Path) -> None:
    """Generate example-conditioned audio.

    The full build pipeline lands in sessions 33-34. Today this just confirms
    the CLI surface is wired and reports the inputs that would be used.
    """
    click.echo(
        f"uasi-toolkit {__version__}  [mimic build — pipeline pending sessions 33-34]"
    )
    click.echo(f"real reference: {real_ref}")
    click.echo(f"template set:   {template}")
    click.echo(f"output dir:     {out_dir}")


if __name__ == "__main__":
    main()
