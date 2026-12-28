"""x68pic.tools（BitStream、色変換、ディザ）のテスト。"""

import io

import numpy as np
import pytest

from x68pic.tools import (
    BitStream,
    bayer_dither_grayscale,
    decode_color,
    encode_color,
    floyd_dither_grayscale,
)


def test_bitstream_roundtrip():
    buf = io.BytesIO()
    bs = BitStream(buf)
    values = [(1, 1), (3, 5), (16, 0xBEEF), (7, 0), (24, 0xABCDEF), (4, 9)]
    for bits, value in values:
        bs.write(bits, value)
    assert bs.size == sum(bits for bits, _ in values)
    bs.flush()  # バイト境界までパディングされる

    bs = BitStream(buf.getvalue())
    for bits, value in values:
        assert bs.read(bits) == value


def test_bitstream_bytes_and_read_until():
    buf = io.BytesIO()
    bs = BitStream(buf)
    bs.write_bytes(b"PIChello\x1a")
    bs.write(8, 0x42)
    bs.flush()

    bs = BitStream(buf.getvalue())
    assert bs.read_bytes(3) == b"PIC"
    assert bs.read_until(b"\x1a") == b"hello"
    assert bs.read(8) == 0x42


def test_bitstream_read_past_eof():
    bs = BitStream(b"\x00")
    with pytest.raises(EOFError):
        bs.read(16)


@pytest.mark.parametrize(
    ("format", "rgb", "code"),
    [
        ("g5r5b5", (255, 0, 0), 31 << 5),
        ("g5r5b5", (0, 255, 0), 31 << 10),
        ("g5r5b5", (0, 0, 255), 31),
        ("r5g5b5", (255, 0, 0), 31 << 10),  # MAC
        ("g4r4b4", (255, 255, 255), 0xFFF),
        ("g8r8b8", (0x12, 0x34, 0x56), 0x341256),
    ],
)
def test_encode_color_known_values(format, rgb, code):
    im = np.array([[rgb]], dtype=np.uint8)
    assert encode_color(im, format, order="rgb")[0, 0] == code


def test_decode_color_order():
    # g5r5b5 の赤
    color = np.array([[31 << 5]], dtype=np.uint16)
    assert decode_color(color, "g5r5b5", order="rgb")[0, 0].tolist() == [255, 0, 0]
    assert decode_color(color, "g5r5b5", order="bgr")[0, 0].tolist() == [0, 0, 255]


@pytest.mark.parametrize(
    "func", [bayer_dither_grayscale, floyd_dither_grayscale]
)
@pytest.mark.parametrize("bits", [1, 4, 5])
def test_dither_grayscale_levels(func, bits):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (32, 32), dtype=np.uint8)
    out = func(image, bits)
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert len(np.unique(out)) <= 2**bits


def test_floyd_dither_keeps_average():
    func = floyd_dither_grayscale
    image = np.full((64, 64), 128, dtype=np.uint8)
    out = func(image, 4)
    assert abs(out.astype(float).mean() - 128) < 4


@pytest.mark.parametrize(
    "func", [bayer_dither_grayscale, floyd_dither_grayscale]
)
@pytest.mark.parametrize("bits", [0, 8])
def test_dither_grayscale_invalid_bits(func, bits):
    with pytest.raises(ValueError):
        func(np.zeros((4, 4), dtype=np.uint8), bits)
