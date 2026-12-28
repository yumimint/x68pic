"""x68pic コマンドのテスト（サブプロセス経由）。

cli/main.py はインポート時に parse_args() が走るため、
モジュールとして読み込まずコマンドとして実行して確認する。
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

import x68pic

SRC = Path(__file__).resolve().parent.parent / "src"


def run_cli(*args, cwd):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "x68pic.cli.main", *map(str, args)],
        check=False,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.fixture
def png_path(tmp_path):
    path = tmp_path / "input.png"
    Image.new("RGB", (64, 48), (200, 100, 50)).save(path)
    return path


def test_cli_encode_then_decode(tmp_path, png_path):
    result = run_cli(png_path, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    pic = tmp_path / "input.pic"
    assert pic.exists()
    assert x68pic.header(pic.read_bytes()).bpp == 15

    pic.rename(tmp_path / "roundtrip.pic")
    result = run_cli(tmp_path / "roundtrip.pic", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    out = Image.open(tmp_path / "roundtrip.png")
    assert out.size == (64, 48)


def test_cli_refuses_overwrite_without_force(tmp_path, png_path):
    assert run_cli(png_path, cwd=tmp_path).returncode == 0
    result = run_cli(png_path, cwd=tmp_path)
    assert result.returncode == 1

    result = run_cli("--force", png_path, cwd=tmp_path)
    assert result.returncode == 0, result.stderr


def test_cli_version(tmp_path):
    result = run_cli("--version", cwd=tmp_path)
    assert result.returncode == 0
    assert x68pic.__version__ in result.stdout


def test_cli_reform_limit_and_padding(tmp_path):
    path = tmp_path / "wide.png"
    Image.new("RGB", (100, 50), (10, 20, 30)).save(path)

    result = run_cli("--reform", "L50", path, tmp_path / "a.pic", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    hd = x68pic.header((tmp_path / "a.pic").read_bytes())
    assert (hd.width, hd.height) == (50, 25)

    result = run_cli("--reform", "1:1", path, tmp_path / "b.pic", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    hd = x68pic.header((tmp_path / "b.pic").read_bytes())
    assert (hd.width, hd.height) == (100, 100)


def test_cli_bpp_type_options(tmp_path, png_path):
    result = run_cli("-t1", "-b12", png_path, tmp_path / "va.pic", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    hd = x68pic.header((tmp_path / "va.pic").read_bytes())
    assert hd.type is x68pic.MachineType.PC88VA
    assert hd.bpp == 12


def test_cli_module_import_does_not_parse_args(tmp_path):
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", "import x68pic.cli.main; print('imported')", "--help"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "imported" in result.stdout


def test_lightning_collect_pic_paths(tmp_path):
    from x68pic.cli.lightning import collect_pic_paths

    (tmp_path / "a.PIC").touch()
    (tmp_path / "b.pic").touch()
    (tmp_path / "c.png").touch()
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.Pic").touch()
    assert [p.name for p in collect_pic_paths([tmp_path])] == [
        "a.PIC",
        "b.pic",
        "d.Pic",
    ]
