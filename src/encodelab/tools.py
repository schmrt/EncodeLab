"""Running external tools and recording their versions."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class ToolError(RuntimeError):
    """An external tool is missing or failed."""


@dataclass(frozen=True)
class Result:
    args: list[str]
    returncode: int
    stdout: str
    stderr: str


def require(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise ToolError(
            f"{name} not found on PATH. Run encodelab inside the worker container "
            f"(docker compose run --rm worker ...) or install {name}."
        )
    return path


def run(
    args: list[str | Path], *, check: bool = True, log: Path | None = None, cwd: Path | None = None
) -> Result:
    """Run a command, capturing output. With `log`, stdout+stderr are also saved there."""
    argv = [str(a) for a in args]
    require(argv[0])
    proc = subprocess.run(argv, capture_output=True, text=True, errors="replace", cwd=cwd)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "$ " + " ".join(argv) + "\n\n--- stdout ---\n" + proc.stdout + "\n--- stderr ---\n" + proc.stderr
        )
    result = Result(argv, proc.returncode, proc.stdout, proc.stderr)
    if check and proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-15:])
        raise ToolError(f"{argv[0]} exited with {proc.returncode}:\n{tail}")
    return result


def _first_match(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, re.MULTILINE)
    return m.group(1).strip() if m else None


def versions() -> dict[str, str | None]:
    """Versions of every tool that can change an encode or a score. Stored with each result."""
    out: dict[str, str | None] = {}

    if shutil.which("HandBrakeCLI"):
        r = run(["HandBrakeCLI", "--version"], check=False)
        out["handbrake"] = _first_match(r"^HandBrake (\S+)", r.stdout + r.stderr)
    else:
        out["handbrake"] = None

    if shutil.which("ffmpeg"):
        r = run(["ffmpeg", "-hide_banner", "-version"], check=False)
        out["ffmpeg"] = _first_match(r"^ffmpeg version (\S+)", r.stdout)
    else:
        out["ffmpeg"] = None

    if shutil.which("vmaf"):
        r = run(["vmaf", "--version"], check=False)
        out["libvmaf"] = (r.stdout + r.stderr).strip() or None
    else:
        out["libvmaf"] = None

    out["ssimulacra2"] = (
        os.environ.get("ENCODELAB_SSIMULACRA2_VERSION", "unknown") if shutil.which("ssimulacra2") else None
    )
    return out
