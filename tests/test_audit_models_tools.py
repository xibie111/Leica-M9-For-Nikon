"""Regression checks for model preflight and optional research tool boundaries."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from m9 import qnn_backend
from m9.torch_backend import DEF_WEIGHTS, TorchBackend


ROOT = Path(__file__).resolve().parents[1]
WIDE_LONGDOUBLE = np.finfo(np.longdouble).max > np.finfo(np.float64).max


@pytest.mark.parametrize("name,value", [
    ("tail_up1_conv_transpose", None),
    ("tail_up2_conv_transpose", None),
    ("tail_up1_conv_transpose", np.array([1.0, 1.0])),
    ("tail_up1_conv_transpose", np.array(1.0)),
    ("tail_up2_conv_transpose", np.full(32, np.nan)),
    ("tail_up2_conv_transpose", np.full(32, np.inf)),
    ("tail_up2_conv_transpose", np.r_[np.ones(31), 2.0]),
    pytest.param("tail_up2_conv_transpose",
                 np.full(32, np.longdouble("1e400")) if WIDE_LONGDOUBLE else np.ones(32),
                 marks=pytest.mark.skipif(not WIDE_LONGDOUBLE, reason="Requires extended long double"),
                 id="finite-gain-overflows-python-float"),
])
def test_strict_preflight_rejects_missing_or_invalid_upsampling_gain(monkeypatch, tmp_path,
                                                                   name, value):
    pytest.importorskip("torch")
    with np.load(Path(DEF_WEIGHTS) / "low.npz") as archive:
        weights = {key: archive[key] for key in archive.files if key != name + "/gain"}
    if value is not None:
        weights[name + "/gain"] = value
    np.savez(tmp_path / "low.npz", **weights)
    for model in ("high", "colorfix"):
        (tmp_path / f"{model}.npz").touch()
    monkeypatch.setenv("M9_WEIGHTS", str(tmp_path))
    with pytest.raises(RuntimeError, match="upsampling gain"):
        TorchBackend.create(device="cpu", strict=True)


@pytest.mark.skipif(os.name != "posix", reason="Executes a local POSIX stand-in for the QNN runner")
@pytest.mark.parametrize("windows", [False, True], ids=["native-argv", "wsl-shell-quoting"])
def test_qnn_paths_with_quotes_and_shell_characters_stay_literal(monkeypatch, tmp_path, windows):
    sdk = tmp_path / "sdk'; touch PWNED; #"
    models = tmp_path / "models' quoted"
    scratch = tmp_path / "scratch' quoted"
    models.mkdir()
    scratch.mkdir()
    (models / "styletrans_low.bin").write_bytes(b"context")
    runner = sdk / "bin" / "x86_64-linux-clang" / "qnn-net-run"
    runner.parent.mkdir(parents=True)
    runner.write_text(f"#!{sys.executable}\n" + '''import os
from pathlib import Path
import sys
args = sys.argv[1:]
def option(name):
    return args[args.index(name) + 1]
sdk = Path(__file__).resolve().parents[2]
assert os.environ['LD_LIBRARY_PATH'] == str(sdk / 'lib' / 'x86_64-linux-clang')
assert option('--backend') == str(sdk / 'lib' / 'x86_64-linux-clang' / 'libQnnHtp.so')
assert Path(option('--retrieve_context')).read_bytes() == b'context'
for index, line in enumerate(Path(option('--input_list')).read_text().splitlines()):
    assert len(Path(line.split(':=')[1]).read_bytes()) == 24
    output = Path(option('--output_dir')) / f'Result_{index}' / 'output_native.raw'
    output.parent.mkdir(parents=True)
    output.write_bytes(bytes(range(18)))
''', encoding="utf-8")
    runner.chmod(0o755)
    backend = qnn_backend.QnnSimBackend(str(sdk), str(models), jobs=1)
    backend.windows = windows
    monkeypatch.setenv("M9_TMP", str(scratch))
    monkeypatch.setitem(qnn_backend.SHAPES, "low", (2, 3, 3))
    if windows:
        # Execute the exact WSL shell payload locally; this does not require WSL.
        real_run = subprocess.run

        def run_wsl_command(args, **kwargs):
            assert args[:2] == ["wsl", "-d"] and args[-3:-1] == ["bash", "-c"]
            return real_run(["bash", "-c", args[-1]], **kwargs)

        monkeypatch.setattr(qnn_backend.subprocess, "run", run_wsl_command)
    output = backend.run("low", np.zeros((1, 2, 3, 4), np.float32))
    np.testing.assert_array_equal(output, np.arange(18).reshape(1, 2, 3, 3))
    assert not list(tmp_path.rglob("PWNED"))
    assert not list(scratch.iterdir())


EXTRACTORS = [
    ("tools/extract_system.sh", "system_a.img", "system.log"),
    ("tools/extract_camapk.sh", "product_a.img", "product.log"),
    ("decode/tools/extract_system.sh", "system_a.img", "system.log"),
]


@pytest.mark.skipif(os.name != "posix", reason="Bash ROM extraction tools")
@pytest.mark.parametrize("relative,image,log", EXTRACTORS)
@pytest.mark.parametrize("status", [0, 7], ids=["success", "extraction-failure"])
@pytest.mark.parametrize("explicit_rom", [False, True], ids=["default-rom", "explicit-rom"])
def test_extraction_preserves_inputs_and_logs(tmp_path, relative, image, log, status, explicit_rom):
    project = tmp_path / "project with spaces"
    script = project / relative
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / relative, script)
    rom = tmp_path / "ROM with ' quotes" if explicit_rom else script.parent.parent / "rom"
    rom.mkdir()
    source = rom / image
    source.write_bytes(b"original ROM image")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fsck = bindir / "fsck.erofs"
    fsck.write_text('''#!/bin/sh
printf 'fixture extraction log\n'
if [ "$FSCK_STATUS" != 0 ]; then exit "$FSCK_STATUS"; fi
case "$1" in
  --extract=system) mkdir -p system/system/bin; touch system/system/bin/linker64 ;;
  --extract=ptmp) mkdir -p ptmp/priv-app/MiuiCamera; printf apk > ptmp/priv-app/MiuiCamera/MiuiCamera.apk ;;
esac
''', encoding="utf-8")
    fsck.chmod(0o755)
    env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ.get("PATH", ""),
               FSCK_STATUS=str(status))
    command = ["bash", str(script)] + ([str(rom)] if explicit_rom else [])
    result = subprocess.run(command, cwd=tmp_path, env=env,
                            capture_output=True, text=True)
    assert result.returncode == status, result.stderr
    assert source.read_bytes() == b"original ROM image"
    assert (rom / log).read_text() == "fixture extraction log\n"
    if status != 0:
        assert not (rom / "apk").exists()
        assert not (project / "emu").exists()


@pytest.mark.skipif(os.name != "posix", reason="Bash ROM extraction tools")
@pytest.mark.parametrize("relative,image,log", EXTRACTORS)
def test_failed_rom_directory_change_leaves_callers_files_untouched(tmp_path, relative, image, log):
    script = tmp_path / "project" / relative
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / relative, script)
    caller = tmp_path / "caller"
    caller.mkdir()
    source = caller / image
    source.write_bytes(b"caller image must survive")
    result = subprocess.run(["bash", str(script)], cwd=caller, capture_output=True, text=True)
    assert result.returncode != 0
    assert source.read_bytes() == b"caller image must survive"
    assert not (caller / log).exists()
