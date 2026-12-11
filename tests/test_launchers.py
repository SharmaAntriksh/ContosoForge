"""Check the double-click launchers in the repo root and the venv sync they rely on."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = ("Generate Dataset.cmd", "Open Web UI.cmd")


def _commands(name: str) -> list[str]:
    """Return the launcher's lines that are not blank or comments."""
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().lower().startswith("rem")]


@pytest.mark.parametrize("name", LAUNCHERS)
def test_launcher_calls_scripts_that_exist(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    scripts = re.findall(r"scripts\\([\w.]+\.ps1)", text)
    assert scripts, name
    for script in scripts:
        assert (ROOT / "scripts" / script).is_file(), (name, script)


@pytest.mark.parametrize("name", LAUNCHERS)
def test_launcher_has_crlf_line_endings(name):
    # cmd.exe can miss goto labels in LF-only batch files.
    data = (ROOT / name).read_bytes()
    assert b"\n" in data
    assert data.count(b"\n") == data.count(b"\r\n"), name


def test_gitattributes_checks_out_batch_files_with_crlf():
    rules = {
        line.split()[0]: line.split()[1:]
        for line in (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    for pattern in ("*.cmd", "*.bat"):
        assert "eol=crlf" in rules.get(pattern, []), pattern


def test_generate_launcher_runs_config_yaml_as_is():
    # Settings live in config.yaml; the launcher passes no overrides.
    call = next(c for c in _commands("Generate Dataset.cmd") if c.startswith("powershell.exe"))
    assert call.endswith('scripts\\run_generator.ps1"'), call


def test_web_launcher_ends_with_the_powershell_call():
    # Nothing may run after the web UI stops, so Ctrl+C or closing the
    # window cannot fall through to a misleading error message.
    last = _commands("Open Web UI.cmd")[-1]
    assert last.startswith("powershell.exe"), last
    assert "run_web.ps1" in last and "-PauseOnError" in last


@pytest.mark.parametrize("script", ["run_generator.ps1", "run_web.ps1"])
def test_launcher_sync_keeps_extra_packages(script):
    text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
    calls = re.findall(r"&\s*\$Sync\b[^\n]*", text, flags=re.I)
    assert calls, script
    assert all("-Inexact" in call for call in calls), calls


@pytest.mark.parametrize("shell", ["powershell.exe", "pwsh"])
def test_uv_sync_args_inexact(shell):
    executable = shutil.which(shell)
    if executable is None:
        pytest.skip(f"{shell} unavailable")
    common = ROOT / "scripts" / "_common.ps1"
    command = (
        f". '{common}'; "
        "(Build-UvSyncArgs -ProjectRoot 'x' -Inexact) -join ' '; "
        "(Build-UvSyncArgs -ProjectRoot 'x') -join ' '"
    )
    result = subprocess.run(
        [executable, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
        capture_output=True, text=True, timeout=60, check=True,
    )
    inexact, exact = result.stdout.strip().splitlines()
    assert inexact.split() == ["sync", "--project", "x", "--no-dev", "--inexact"]
    assert "--inexact" not in exact.split()
