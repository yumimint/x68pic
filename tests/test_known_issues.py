"""既知の問題を固定するテスト。

2026-12-29 のコードレビューで見つかった不具合を xfail として記録する。
修正したら XPASS(strict) で落ちるので、その時点で xfail を外すこと。
"""

import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import x68pic
from x68pic import MachineType as MT
from x68pic.impl import _decode_pixel, _encode_length
from x68pic.tools import BitStream, bayer_dither_grayscale, decode_color

from conftest import encode_to_bytes
from test_cli import run_cli

xfail = pytest.mark.xfail(strict=True)


@xfail(reason="終端バイトのないヘッダで read_until が無限ループする")
def test_truncated_header_does_not_hang():
    src = Path(__file__).resolve().parent.parent / "src"
    env = dict(os.environ, PYTHONPATH=str(src))
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import x68pic; x68pic.header(b'PICabc')"],
            env=env,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("header() がハングした")
    assert result.returncode != 0
    assert "EOFError" in result.stderr or "PicFormatError" in result.stderr


@xfail(reason="PC-88VA mode2 は奇数幅で ValueError になる")
def test_pc88va_mode2_odd_width():
    im = Image.new("RGB", (53, 36), (200, 100, 50))
    data = encode_to_bytes(im, bpp=8, type=MT.PC88VA, mode=2)
    assert x68pic.decode(data).size == (53, 36)


@xfail(reason="輝度ビット(i)がデコードで無効化されている")
def test_intensity_bit_affects_decode():
    # r=16, i=0 と i=1
    codes = np.array([[16 << 5, (16 << 5) | 1]], dtype=np.uint16)
    rgb = decode_color(codes, "g5r5b5i1", order="rgb")[0]
    assert rgb[1, 0] > rgb[0, 0]


@xfail(reason="左端を越えた連鎖点が右端に書き込まれる（負インデックス）")
def test_chain_crossing_left_edge_is_dropped():
    buf = io.BytesIO()
    bs = BitStream(buf)
    _encode_length(bs.write, 1)  # 最初のピクセルが変化点
    bs.write(1, 1)  # 連鎖あり
    bs.write(2, 1)  # dx=-1（x=0 から左へ）
    bs.write(3, 0)  # 連鎖終わり
    _encode_length(bs.write, 3)  # 2ピクセル埋めて i=3 が変化点
    bs.write(1, 0)  # 連鎖なし
    _encode_length(bs.write, 5)  # 残りを埋める
    bs.flush()

    colors = iter([9, 5])
    pixel = np.zeros((2, 4), dtype=np.uint8)
    _decode_pixel(pixel, BitStream(buf.getvalue()).read, lambda: next(colors))
    assert pixel.tolist() == [[9, 9, 9, 5], [5, 5, 5, 5]]


@xfail(reason="GP以外で pal_bits を指定すると読めないPICが生成される")
def test_pal_bits_outside_gp_is_rejected(sample_image):
    with pytest.raises(ValueError):
        encode_to_bytes(sample_image, bpp=4, type=MT.X68, pal_bits=5)


@pytest.mark.parametrize("mode", ["L", "LA", "1"])
@xfail(reason="グレースケール等のPillowモードをエンコードできない")
def test_encode_grayscale_modes(mode):
    im = Image.new(mode, (16, 16), 128)
    out = x68pic.decode(encode_to_bytes(im))
    assert out.size == (16, 16)


@xfail(reason="Bayerディザの平均輝度が最大1ステップ分明るく偏る")
def test_bayer_dither_keeps_average():
    image = np.full((64, 64), 128, dtype=np.uint8)
    out = bayer_dither_grayscale(image, 4)
    assert abs(out.astype(float).mean() - 128) < 4


@xfail(reason="インデックスカラーではディザが効かない")
def test_dither_indexed_color(gradient_image):
    plain = encode_to_bytes(gradient_image, bpp=8, type=MT.X68)
    dithered = encode_to_bytes(
        gradient_image, bpp=8, type=MT.X68, dither=x68pic.Dither.Bayer
    )
    assert dithered != plain


@xfail(reason="GPヘッダの sx=0 / sy=0 が 0xFFFF になってしまう")
def test_gp_header_zero_coordinates():
    head = x68pic.new_header(bpp=15, width=8, height=8, type=MT.GP, sx=0, sy=0)
    hd = x68pic.header(head)
    assert (hd.sx, hd.sy) == (0, 0)


@xfail(reason="Shift_JIS外バイトを含むコメントを書き戻せない")
def test_comment_surrogate_roundtrip():
    data = encode_to_bytes(Image.new("RGB", (4, 4)), comment=b"\xff\xfeabc")
    hd = x68pic.header(data)
    head = x68pic.new_header(
        bpp=hd.bpp, width=hd.width, height=hd.height,
        type=hd.type, mode=hd.mode, comment=hd.comment,
    )
    assert x68pic.header(head).comment == hd.comment


@xfail(reason="split_pic は seek できないストリームで失敗する")
def test_split_pic_non_seekable(sample_image):
    data = encode_to_bytes(sample_image, bpp=15)

    class NoSeek(io.BytesIO):
        def seekable(self):
            return False

        def seek(self, *args):
            raise io.UnsupportedOperation("seek")

    head, body = x68pic.split_pic(NoSeek(data))
    assert x68pic.decode(head + body).size == sample_image.size


@xfail(reason="壊れたPICでCLIがトレースバックを出す")
def test_cli_truncated_pic_no_traceback(tmp_path, sample_image):
    data = encode_to_bytes(sample_image, bpp=15)
    path = tmp_path / "broken.pic"
    path.write_bytes(data[: len(data) // 2])
    result = run_cli(path, cwd=tmp_path)
    assert result.returncode != 0
    assert "Traceback" not in result.stderr


@xfail(reason="--reform の余白追加が場合によりクロップになる")
def test_cli_reform_padding_does_not_crop(tmp_path):
    path = tmp_path / "panorama.png"
    Image.new("RGB", (1000, 10), (10, 20, 30)).save(path)
    result = run_cli("--reform", "16:9", path, tmp_path / "out.pic", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    hd = x68pic.header((tmp_path / "out.pic").read_bytes())
    assert hd.width >= 1000
    assert hd.width / hd.height == pytest.approx(16 / 9, rel=0.02)
