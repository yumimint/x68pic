"""エンコード→デコードのラウンドトリップテスト。"""

import numpy as np
import pytest
from conftest import encode_to_bytes
from PIL import Image

import x68pic
from x68pic import MachineType as MT

ALL_FORMATS = [
    (MT.X68, 4),
    (MT.X68, 8),
    (MT.X68, 15),
    (MT.X68, 16),
    (MT.GP, 4),
    (MT.GP, 8),
    (MT.GP, 12),
    (MT.GP, 15),
    (MT.GP, 16),
    (MT.GP, 24),
    (MT.PC88VA, 8),
    (MT.PC88VA, 12),
    (MT.PC88VA, 16),
    (MT.FMTOWNS, 15),
    (MT.MAC, 15),
]


@pytest.mark.parametrize(("mtype", "bpp"), ALL_FORMATS)
def test_roundtrip_all_formats(sample_image, mtype, bpp):
    data = encode_to_bytes(sample_image, bpp=bpp, type=mtype)

    hd = x68pic.header(data)
    assert hd.type is mtype
    assert hd.bpp == bpp
    assert (hd.width, hd.height) == sample_image.size

    out = x68pic.decode(data)
    assert isinstance(out, Image.Image)
    assert out.size == sample_image.size

    # デコード結果を再エンコードしても絵が変わらない（量子化の安定性）
    if out.mode == "P":
        out_rgb = out.convert("RGB")
    else:
        out_rgb = out
    data2 = encode_to_bytes(out_rgb, bpp=bpp, type=mtype)
    out2 = x68pic.decode(data2)
    if out2.mode == "P":
        out2 = out2.convert("RGB")
    assert np.array_equal(np.asarray(out_rgb), np.asarray(out2))


@pytest.mark.parametrize("size", [(1, 1), (1, 17), (19, 1), (2, 2), (3, 3)])
@pytest.mark.parametrize("bpp", [4, 8, 15, 16])
def test_roundtrip_tiny_images(size, bpp):
    im = Image.new("RGB", size, (200, 100, 50))
    out = x68pic.decode(encode_to_bytes(im, bpp=bpp, type=MT.X68))
    assert out.size == size


def test_gp24_is_lossless(sample_image):
    data = encode_to_bytes(sample_image, bpp=24, type=MT.GP)
    out = x68pic.decode(data)
    assert np.array_equal(np.asarray(out), np.asarray(sample_image))


@pytest.mark.parametrize(
    ("color", "expected"),
    [
        ((0, 0, 0), (0, 0, 0)),
        ((255, 255, 255), (255, 255, 255)),
        ((255, 0, 0), (255, 0, 0)),
        ((0, 255, 0), (0, 255, 0)),
        ((0, 0, 255), (0, 0, 255)),
    ],
)
def test_x68_15bpp_primary_colors(color, expected):
    im = Image.new("RGB", (8, 8), color)
    out = x68pic.decode(encode_to_bytes(im, bpp=15, type=MT.X68))
    assert out.getpixel((0, 0)) == expected


def test_vertical_stripes_chain():
    """縦縞は連鎖符号化の経路を通る。表現可能な色なら完全一致する。"""
    arr = np.zeros((64, 32, 3), dtype=np.uint8)
    arr[:, ::2] = (255, 0, 0)
    arr[:, 1::2] = (0, 0, 255)
    im = Image.fromarray(arr)
    out = x68pic.decode(encode_to_bytes(im, bpp=15, type=MT.X68))
    assert np.array_equal(np.asarray(out), arr)


def test_many_colors_color_cache():
    """色キャッシュ（128色）を溢れるランダム画像でも壊れない。"""
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    data = encode_to_bytes(Image.fromarray(arr), bpp=15, type=MT.X68)
    out = x68pic.decode(data)
    # 5bit量子化の誤差範囲に収まる
    assert np.abs(np.asarray(out, dtype=int) - arr.astype(int)).max() <= 8


def test_indexed_image_pixel_indices_preserved():
    im = Image.new("P", (16, 16))
    palette = [0] * 768
    palette[0:12] = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]
    im.putpalette(palette)
    pixels = (np.arange(256) % 4).astype(np.uint8).reshape(16, 16)
    im = Image.fromarray(pixels, mode="P")
    im.putpalette(palette)

    out = x68pic.decode(encode_to_bytes(im, bpp=4, type=MT.X68))
    assert out.mode == "P"
    assert np.array_equal(np.asarray(out), pixels)


def test_auto_bpp_selection(sample_image):
    # RGB はデフォルト15bit / X68
    hd = x68pic.header(encode_to_bytes(sample_image))
    assert (hd.type, hd.bpp) == (MT.X68, 15)

    # bppだけ指定すると対応する機種が選ばれる
    hd = x68pic.header(encode_to_bytes(sample_image, bpp=12))
    assert hd.bpp == 12
    hd = x68pic.header(encode_to_bytes(sample_image, bpp=24))
    assert (hd.type, hd.bpp) == (MT.GP, 24)


def test_auto_bpp_for_indexed():
    im = Image.new("P", (8, 8))
    im.putpalette([0] * 768)
    im.putpixel((0, 0), 15)
    assert x68pic.header(encode_to_bytes(im)).bpp == 4

    im.putpixel((0, 0), 200)
    assert x68pic.header(encode_to_bytes(im)).bpp == 8


def test_decode_output_types(sample_image):
    data = encode_to_bytes(Image.new("RGB", (4, 4), (255, 128, 0)), bpp=15)

    pil = x68pic.decode(data)
    assert isinstance(pil, Image.Image)

    rgb = x68pic.decode(data, "rgb")
    assert isinstance(rgb, np.ndarray)
    assert rgb.shape == (4, 4, 3)
    assert rgb[0, 0, 0] == 255  # R
    assert rgb[0, 0, 2] == 0  # B

    bgr = x68pic.decode(data, "bgr")
    assert bgr[0, 0, 0] == 0  # B
    assert bgr[0, 0, 2] == 255  # R

    assert x68pic.decode(data, None) is None

    with pytest.raises(ValueError):
        x68pic.decode(data, "xyz")


def test_decode_aux_out(sample_image):
    data = encode_to_bytes(sample_image, bpp=8, type=MT.X68)
    aux = {}
    x68pic.decode(data, aux_out=aux)
    assert aux["header"].bpp == 8
    assert aux["format"] == "index"
    assert aux["pal"] is not None
    assert aux["pixel"].shape == (sample_image.height, sample_image.width)
    head_bits, body_bits = aux["read_bits"]
    assert head_bits % 8 == 0
    assert head_bits + body_bits <= len(data) * 8


def test_encode_numpy_order():
    arr = np.zeros((4, 4, 3), dtype=np.uint8)
    arr[..., 0] = 255  # 先頭チャネルが最大

    out = x68pic.decode(encode_to_bytes(arr, order="rgb", bpp=15))
    assert out.getpixel((0, 0)) == (255, 0, 0)

    out = x68pic.decode(encode_to_bytes(arr, order="bgr", bpp=15))
    assert out.getpixel((0, 0)) == (0, 0, 255)


@pytest.mark.parametrize("dither", [x68pic.Dither.Bayer, x68pic.Dither.FloydSteinberg])
def test_dither_direct_color(gradient_image, dither):
    plain = encode_to_bytes(gradient_image, bpp=15, type=MT.X68)
    dithered = encode_to_bytes(gradient_image, bpp=15, type=MT.X68, dither=dither)
    assert dithered != plain
    assert x68pic.decode(dithered).size == gradient_image.size


def test_dither_none_equals_unspecified(gradient_image):
    assert encode_to_bytes(
        gradient_image, bpp=15, dither=x68pic.Dither.NONE
    ) == encode_to_bytes(gradient_image, bpp=15)


def test_pc88va_mode2_even_size(sample_image):
    im = sample_image.resize((52, 36))
    data = encode_to_bytes(im, bpp=8, type=MT.PC88VA, mode=2)
    hd = x68pic.header(data)
    assert (hd.bpp, hd.mode, hd.width, hd.height) == (16, 2, 52, 18)
    out = x68pic.decode(data)
    assert out.size == (52, 36)


def test_pc88va_mode2_odd_height_padded(sample_image):
    """現行仕様: 奇数高さは1行パディングされて高さ+1で戻る。"""
    im = sample_image.resize((52, 37))
    data = encode_to_bytes(im, bpp=8, type=MT.PC88VA, mode=2)
    assert x68pic.decode(data).size == (52, 38)


def test_pc88va_8bpp_decode_is_indexed():
    im = Image.new("RGB", (8, 8), (255, 0, 0))
    out = x68pic.decode(encode_to_bytes(im, bpp=8, type=MT.PC88VA))
    assert out.mode == "P"
    assert out.convert("RGB").getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"bpp": 7, "type": MT.X68}, ValueError),
        ({"bpp": 12, "type": MT.X68}, ValueError),
        ({"type": 99}, ValueError),
    ],
)
def test_encode_invalid_bpp_type(sample_image, kwargs, exc):
    with pytest.raises(exc):
        encode_to_bytes(sample_image, **kwargs)


def test_encode_invalid_image():
    with pytest.raises(TypeError):
        encode_to_bytes("not an image")
    with pytest.raises(ValueError):
        encode_to_bytes(np.zeros((4, 4, 3), dtype=np.float32), order="rgb")
    with pytest.raises(ValueError):
        # 2次元配列はパレット必須
        encode_to_bytes(np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        # 3次元配列にパレットは不要
        encode_to_bytes(
            np.zeros((4, 4, 3), dtype=np.uint8), order="rgb", pal=[0, 0, 0]
        )


@pytest.mark.parametrize("mode", ["RGBA", "CMYK", "L", "LA"])
def test_encode_pillow_modes(mode):
    im = Image.new(mode, (16, 16))
    out = x68pic.decode(encode_to_bytes(im, bpp=15))
    assert out.size == (16, 16)
    assert out.mode == "RGB"


def test_encode_validation(sample_image):
    with pytest.raises(ValueError):
        encode_to_bytes(sample_image, mode=16)
    with pytest.raises(ValueError):
        encode_to_bytes(sample_image, comment="a\x1ab")
    with pytest.raises(ValueError):
        encode_to_bytes(np.zeros((1, 65536, 3), dtype=np.uint8), order="rgb")
    with pytest.raises(ValueError):
        encode_to_bytes(np.zeros((4, 4, 3), dtype=np.uint8), order="xyz")
    with pytest.raises(ValueError):
        encode_to_bytes(np.zeros((0, 4, 3), dtype=np.uint8), order="rgb")


def test_decode_progress_callback(sample_image):
    data = encode_to_bytes(sample_image, bpp=15)
    calls = []
    x68pic.decode(
        data,
        progress=lambda pixel, done: calls.append((pixel.shape, done)),
        progress_step=100,
    )
    assert len(calls) > 1
    assert calls[-1] == ((sample_image.height, sample_image.width),
                         sample_image.width * sample_image.height)
    assert [done for _, done in calls] == sorted(done for _, done in calls)


def test_intensity_bit_exact_values():
    from x68pic.tools import decode_color

    codes = np.array([[16 << 6, (16 << 6) | 1]], dtype=np.uint16)
    rgb = decode_color(codes, "g5r5b5i1", order="rgb")[0]
    # (16*2+0)/63*255=129.5->130, (16*2+1)/63*255=133.6->134
    assert rgb[:, 0].tolist() == [130, 134]
