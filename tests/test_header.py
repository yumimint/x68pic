"""ヘッダの読み書きと壊れた入力への耐性のテスト。"""

import io

import pytest
from conftest import encode_to_bytes
from PIL import Image

import x68pic
from x68pic import MachineType as MT


def test_header_fields():
    data = encode_to_bytes(
        Image.new("RGB", (64, 48)), bpp=15, type=MT.X68, mode=3, comment="hello"
    )
    hd = x68pic.header(data)
    assert hd.comment == "hello"
    assert hd.mode == 3
    assert hd.type is MT.X68
    assert (hd.bpp, hd.width, hd.height) == (15, 64, 48)


def test_header_japanese_comment():
    comment = "/MM/XSS:恵美ちゃんカワイイよエミちゃん(*´ω｀*)"
    data = encode_to_bytes(Image.new("RGB", (8, 8)), comment=comment)
    assert x68pic.header(data).comment == comment


def test_new_header_gp_fields():
    head = x68pic.new_header(
        bpp=8,
        width=320,
        height=240,
        type=MT.GP,
        sx=10,
        sy=20,
        aw=4,
        ah=3,
        pal_bits=5,
    )
    hd = x68pic.header(head)
    assert (hd.sx, hd.sy, hd.aw, hd.ah, hd.pal_bits) == (10, 20, 4, 3, 5)


def test_split_pic_and_replace_comment(sample_image):
    """split_pic の docstring にある使い方そのまま。"""
    data = encode_to_bytes(sample_image, bpp=15, comment="before")
    head, body = x68pic.split_pic(io.BytesIO(data))
    assert head + body == data[: len(head) + len(body)]

    meta = x68pic.header(head)._asdict()
    meta["comment"] = "after"
    rebuilt = x68pic.new_header(**meta) + body
    assert x68pic.header(rebuilt).comment == "after"
    assert x68pic.decode(rebuilt).size == sample_image.size


def test_split_pic_bytes_input(sample_image):
    data = encode_to_bytes(sample_image, bpp=15)
    head, body = x68pic.split_pic(data)
    assert x68pic.decode(head + body).size == sample_image.size


def test_invalid_magic():
    with pytest.raises(x68pic.PicFormatError):
        x68pic.header(b"PNG\r\n\x1a\n....")
    with pytest.raises(x68pic.PicFormatError):
        x68pic.decode(b"not a pic file at all")


def test_unknown_machine_type():
    head = bytearray(x68pic.new_header(bpp=15, width=8, height=8))
    head[6] = 7  # mode=0, type=7（未定義）
    with pytest.raises(x68pic.PicFormatError):
        x68pic.header(bytes(head))


def test_unknown_bpp():
    head = bytearray(x68pic.new_header(bpp=15, width=8, height=8))
    head[7:9] = (7).to_bytes(2, "big")
    with pytest.raises(x68pic.PicFormatError):
        x68pic.header(bytes(head))


def test_truncated_body_raises(sample_image):
    data = encode_to_bytes(sample_image, bpp=15)
    with pytest.raises((EOFError, x68pic.PicFormatError)):
        x68pic.decode(data[: len(data) // 2])


def test_header_rejects_zero_and_huge_size():
    head = bytearray(x68pic.new_header(bpp=15, width=8, height=8))
    head[9:11] = (0).to_bytes(2, "big")  # width = 0
    with pytest.raises(x68pic.PicFormatError):
        x68pic.header(bytes(head))

    head = bytearray(x68pic.new_header(bpp=15, width=8, height=8))
    head[9:11] = (65535).to_bytes(2, "big")
    head[11:13] = (65535).to_bytes(2, "big")
    with pytest.raises(x68pic.PicFormatError):
        x68pic.header(bytes(head))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bpp": 15, "width": 70000, "height": 8},
        {"bpp": 15, "width": 8, "height": 0},
        {"bpp": 15, "width": 8, "height": 8, "mode": 16},
        {"bpp": 7, "width": 8, "height": 8},
        {"bpp": 15, "width": 8, "height": 8, "comment": "a\x1ab"},
        {"bpp": 15, "width": 8, "height": 8, "comment": "a\x00b"},
        {"bpp": 4, "width": 8, "height": 8, "pal_bits": 5},  # GP以外
        {"bpp": 15, "width": 8, "height": 8, "type": MT.GP, "aw": 0},
        {"bpp": 15, "width": 8, "height": 8, "type": MT.GP, "sx": 70000},
    ],
)
def test_new_header_validation(kwargs):
    with pytest.raises(ValueError):
        x68pic.new_header(**kwargs)
