"""The import launchers find the repo's .venv without activation, in both PowerShells."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="launchers use the Windows venv layout")

LAUNCHERS = {
    "sqlserver": ("run_sql_server_import", "pyodbc", ["-Server", "unused", "-TrustedConnection"]),
    "postgres": ("run_postgres_import", "psycopg", []),
}


@pytest.fixture(scope="module")
def venv_root(tmp_path_factory):
    """A root whose .venv is real, so the child can report which python ran it."""
    root = tmp_path_factory.mktemp("venv root")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root / ".venv")], check=True, timeout=60)
    return root


def _run_launcher(shell, dialect, root, tmp_path, extra=()):
    """Run the real launcher from a copied tree whose entrypoint only prints sys.prefix.

    PATH's first `python` fails like the Microsoft Store placeholder.
    """
    executable = shutil.which(shell)
    if executable is None:
        pytest.skip(f"{shell} unavailable")

    name, driver, args = LAUNCHERS[dialect]
    (root / "scripts" / "sql").mkdir(parents=True, exist_ok=True)
    for script in ("_common.ps1", f"{name}.ps1"):
        shutil.copy(SCRIPTS / script, root / "scripts" / script)
    (root / "scripts" / "sql" / f"{name}.py").write_text(
        "import sys\nprint('RAN_WITH=' + sys.prefix)\n", encoding="utf-8"
    )

    run_path = tmp_path / "run"
    for folder in ("schema", "load"):
        (run_path / "sql" / dialect / folder).mkdir(parents=True)
        (run_path / "sql" / dialect / folder / "01.sql").write_text("", encoding="utf-8")

    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / f"{driver}.py").write_text("", encoding="utf-8")

    path_dir = tmp_path / "path"
    path_dir.mkdir()
    (path_dir / "python.cmd").write_text("@echo Python was not found 1>&2\n@exit /b 49\n", encoding="utf-8")

    env = {
        **os.environ,
        "PATH": f"{path_dir}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(modules),
        "PGPASSWORD": "unused",
    }
    return subprocess.run(
        [executable, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(root / "scripts" / f"{name}.ps1"),
         "-RunPath", str(run_path), "-Database", "unused", *args, *extra],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("shell", ["powershell.exe", "pwsh"])
@pytest.mark.parametrize("dialect", LAUNCHERS)
def test_uses_repo_venv_without_activation(shell, dialect, venv_root, tmp_path):
    result = _run_launcher(shell, dialect, venv_root, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    ran_with = result.stdout.split("RAN_WITH=")[1].splitlines()[0]
    assert Path(ran_with).samefile(venv_root / ".venv")


@pytest.mark.parametrize("shell", ["powershell.exe", "pwsh"])
@pytest.mark.parametrize("dialect", LAUNCHERS)
def test_explicit_python_beats_repo_venv(shell, dialect, venv_root, tmp_path):
    result = _run_launcher(shell, dialect, venv_root, tmp_path, ["-PythonExe", sys.executable])
    assert result.returncode == 0, result.stdout + result.stderr
    ran_with = result.stdout.split("RAN_WITH=")[1].splitlines()[0]
    assert Path(ran_with).samefile(sys.prefix)


@pytest.mark.parametrize("shell", ["powershell.exe", "pwsh"])
@pytest.mark.parametrize("dialect", LAUNCHERS)
def test_unusable_python_explains_the_fix(shell, dialect, tmp_path):
    result = _run_launcher(shell, dialect, tmp_path / "no venv", tmp_path)
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "Python could not be run" in output
    assert "create_venv.ps1" in output
    assert "RAN_WITH=" not in output
