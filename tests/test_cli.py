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


def _make_pic_bytes(color=(200, 100, 50)):
    import io

    buf = io.BytesIO()
    x68pic.encode(buf, Image.new("RGB", (16, 16), color), bpp=15)
    return buf.getvalue()


def test_cli_batch_zip(tmp_path):
    import zipfile

    archive = tmp_path / "pic.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("disc1/ART.PIC", _make_pic_bytes((255, 0, 0)))
        z.writestr("disc1/art.pic", _make_pic_bytes((0, 255, 0)))  # 同名衝突
        z.writestr("disc2/broken.pic", b"not a pic")
        z.writestr("../evil.pic", _make_pic_bytes((0, 0, 255)))  # パストラバーサル
        z.writestr("readme.txt", "ignore me")

    out = tmp_path / "png"
    result = run_cli(archive, "-o", out, cwd=tmp_path)
    assert result.returncode == 1  # broken.pic がある
    assert "NG: disc2/broken.pic" in result.stderr
    assert (out / "disc1" / "ART.png").exists()
    assert (out / "disc1" / "art_2.png").exists()
    assert (out / "evil.png").exists()
    assert not (tmp_path / "evil.png").exists()
    assert "3件変換, 1件失敗" in result.stdout

    # 再実行は既存をスキップする（衝突分も含めて増えない）
    result = run_cli(archive, "-o", out, cwd=tmp_path)
    assert "0件変換, 1件失敗, 3件スキップ" in result.stdout
    assert not (out / "disc1" / "art_3.png").exists()

    # --force で上書き
    result = run_cli("--force", archive, out, cwd=tmp_path)
    assert "3件変換, 1件失敗, 0件スキップ" in result.stdout


def test_cli_batch_directory(tmp_path):
    src = tmp_path / "pics"
    (src / "sub").mkdir(parents=True)
    (src / "a.pic").write_bytes(_make_pic_bytes())
    (src / "sub" / "B.PIC").write_bytes(_make_pic_bytes())

    result = run_cli(src, cwd=tmp_path)  # 出力先の既定は ./png
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "png" / "a.png").exists()
    assert (tmp_path / "png" / "sub" / "B.png").exists()


def test_cli_batch_rejects_encode_options(tmp_path):
    archive = tmp_path / "pic.zip"
    archive.touch()
    result = run_cli("-b", "15", archive, cwd=tmp_path)
    assert result.returncode == 1
    assert "batch" in result.stderr


def test_lightning_pause_argument():
    from x68pic.cli.lightning import parse_args

    assert parse_args(["somewhere"]).pause == "unset"
    assert parse_args(["somewhere", "--pause"]).pause is None
    assert parse_args(["somewhere", "--pause", "2.5"]).pause == 2.5
    # --pause をパスより前に置いても、パスを秒数として読まない
    args = parse_args(["--pause", "somewhere"])
    assert args.pause is None
    assert [str(p) for p in args.path] == ["somewhere"]
    args = parse_args(["--pause", "somewhere", "--shuffle"])
    assert args.pause is None and args.shuffle
    args = parse_args(["--pause", "2.5", "somewhere"])
    assert args.pause == 2.5
    assert [str(p) for p in args.path] == ["somewhere"]


def test_cli_batch_contact_sheet(tmp_path):
    import zipfile

    archive = tmp_path / "pic.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for i in range(5):
            z.writestr(f"img{i}.pic", _make_pic_bytes((i * 40, 100, 50)))
        z.writestr("broken.pic", b"not a pic")

    out = tmp_path / "png"
    result = run_cli(
        archive,
        "-o",
        out,
        "--sheet",
        "--sheet-cols",
        "2",
        "--sheet-rows",
        "2",
        cwd=tmp_path,
    )
    assert result.returncode == 1  # broken.pic がある
    sheets = sorted((out / "_contact").glob("*.png"))
    assert [p.name for p in sheets] == [
        "contact-001.png",
        "contact-002.png",
    ]
    # 2列x2行: 幅=2*(192+4)+4, 高さ=2*(144+18+4)+4
    with Image.open(sheets[0]) as sheet:
        assert sheet.size == (396, 336)
    assert "コンタクトシート: 2枚作成" in result.stdout

    # 再実行はシートもスキップ
    result = run_cli(
        archive,
        "-o",
        out,
        "--sheet",
        "--sheet-cols",
        "2",
        "--sheet-rows",
        "2",
        cwd=tmp_path,
    )
    assert "コンタクトシート: 0枚作成, 2枚スキップ" in result.stdout


def test_lightning_compute_viewport():
    from x68pic.cli.lightning import compute_viewport

    # 1920x1080に4:3を最大表示すると左右に黒帯
    assert compute_viewport(1920, 1080, 4 / 3) == (240, 0, 1440, 1080)
    assert compute_viewport(1920, 1080, 1.0) == (420, 0, 1080, 1080)
    assert compute_viewport(800, 600, 16 / 9) == (0, 75, 800, 450)


def test_lightning_parser_flags():
    from x68pic.cli.lightning import build_parser

    args = build_parser().parse_args(["somewhere"])
    assert args.windowed is False
    assert args.square is False
    args = build_parser().parse_args(["--windowed", "--square", "--monitor", "1", "x"])
    assert args.windowed and args.square and args.monitor == 1


def test_lightning_enter_during_decode_skips_only_decode(tmp_path):
    """展開中のEnterは画像を飛ばさず、完成画像を表示してpauseに入る。"""
    import io

    import numpy as np
    from PIL import Image

    import x68pic
    from x68pic.cli.lightning import decode_with_show

    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
    buf = io.BytesIO()
    x68pic.encode(buf, noise, bpp=15)
    buf.seek(0)

    class StubViewer:
        def __init__(self):
            self.decoding = False
            self.skip_decode = False
            self.shown = 0

        def set_image_info(self, header):
            pass

        def show(self, rgb):
            self.shown += 1
            # 最初の途中経過表示でEnterを押したことにする
            if self.decoding:
                self.skip_decode = True

    viewer = StubViewer()
    image = decode_with_show(viewer, step=1)(buf)
    assert image is not None
    assert image.size == (64, 64)
    # 途中経過1回 + 完成画像1回だけ（残りの途中経過は表示されない）
    assert viewer.shown == 2
    assert viewer.decoding is False


def test_lightning_shuffle_option():
    from x68pic.cli.lightning import build_parser

    assert build_parser().parse_args(["x"]).shuffle is False
    assert build_parser().parse_args(["--shuffle", "x"]).shuffle is True
    # 打ち間違いも受け付ける
    assert build_parser().parse_args(["--suffle", "x"]).shuffle is True


def test_batch_aspect_options(tmp_path):
    import io
    import zipfile

    from PIL import Image

    import x68pic
    from x68pic.cli.batch import convert_batch

    def pic_bytes(comment=None):
        buf = io.BytesIO()
        x68pic.encode(
            buf,
            Image.new("RGB", (512, 512), (255, 0, 0)),
            bpp=15,
            comment=comment,
        )
        return buf.getvalue()

    src = tmp_path / "pics.zip"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("native.pic", pic_bytes())  # ドット比1.44
        z.writestr("square.pic", pic_bytes("/MM/XSS/:"))  # ドット比0.96

    # resize: 横幅がドット比ぶん伸縮する
    out = tmp_path / "resize"
    assert convert_batch(src, out, aspect="resize") == (2, 0, 0)
    with Image.open(out / "native.png") as im:
        assert im.size == (round(512 * 1.44), 512)
    with Image.open(out / "square.png") as im:
        assert im.size == (round(512 * 0.96), 512)

    # metadata: ピクセルそのまま、pHYs(dpi比)にドット比
    out = tmp_path / "metadata"
    assert convert_batch(src, out, aspect="metadata") == (2, 0, 0)
    with Image.open(out / "native.png") as im:
        assert im.size == (512, 512)
        dpi_x, dpi_y = im.info["dpi"]
        assert dpi_y / dpi_x == pytest.approx(1.44, rel=0.01)

    # 指定なし: そのまま
    out = tmp_path / "plain"
    assert convert_batch(src, out) == (2, 0, 0)
    with Image.open(out / "native.png") as im:
        assert im.size == (512, 512)
        assert "dpi" not in im.info

    with pytest.raises(ValueError):
        convert_batch(src, tmp_path / "x", aspect="bogus")
