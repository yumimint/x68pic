from fractions import Fraction

from x68pic import ut
from x68pic.impl import MachineType, PICHeader


def make_header(
    comment="", type=MachineType.X68, bpp=15, w=512, h=512, aw=None, ah=None, mode=0
):
    return PICHeader(comment, mode, type, bpp, w, h, None, None, aw, ah, None)


def test_parse_extension_header_examples():
    # 仕様書の例
    ext = ut.parse_extension_header("/MM/XY00120035/:")
    assert (ext.x, ext.y) == (12, 35)

    ext = ut.parse_extension_header("/MM/MK/:あればコメント")
    assert ext.mk and ext.comment == "あればコメント"

    ext = ut.parse_extension_header("/MM/MY/XY00320015/MK/:")
    assert ext.my and ext.mk and (ext.x, ext.y) == (32, 15)

    ext = ut.parse_extension_header("/MM/XSS/:正方形モード")
    assert ext.is_square_mode and ext.comment == "正方形モード"

    ext = ut.parse_extension_header("/MM/AU結城　見:")
    assert ext.author == "結城　見"

    # PIC/MM/ の形でも受け付ける
    assert ut.parse_extension_header("PIC/MM/XSS/:").is_square_mode
    # 拡張ヘッダでなければ None
    assert ut.parse_extension_header("ただのコメント") is None
    assert ut.parse_extension_header("") is None
    assert ut.parse_extension_header(None) is None
    # 未知フラグは保持して無視する
    ext = ut.parse_extension_header("/MM/ZZ9/XSS/:")
    assert ext.unknown_flags == ("ZZ9",) and ext.is_square_mode


def test_pixel_aspect_x68():
    # 拡張ヘッダ無し: 512x512モード31kHzとみなしドット比1.44
    assert ut.pixel_aspect(make_header()) == Fraction(144, 100)
    assert ut.display_aspect(make_header()) == Fraction(144, 100)
    assert not ut.is_square_pixel(make_header())

    # XSS: 768x512モード、ほぼ正方形
    hd = make_header("/MM/XSS/:")
    assert ut.pixel_aspect(hd) == Fraction(96, 100)
    assert ut.is_square_pixel(hd)

    # XFL: 15kHz
    assert ut.pixel_aspect(make_header("/MM/XFL/:")) == Fraction(128, 100)

    # 16色は768x512モード強制、横512超も768モードと推定
    assert ut.is_square_pixel(make_header(bpp=4))
    hd = make_header(w=768)
    assert ut.display_aspect(hd) == Fraction(768, 512) * Fraction(96, 100)


def test_pixel_aspect_gp():
    # 統一拡張PIC: mode 0 = 1:1 (正方ドット)。aw/ah は見ない
    hd = make_header(type=MachineType.GP, w=640, h=400, aw=1, ah=1)
    assert ut.pixel_aspect(hd) == 1
    assert ut.display_aspect(hd) == Fraction(8, 5)
    assert ut.is_square_pixel(hd)
    hd = make_header(type=MachineType.GP, aw=36, ah=25)
    assert ut.pixel_aspect(hd) == 1

    # mode 1 = X68K ドット比
    hd = make_header(type=MachineType.GP, mode=1, aw=1, ah=1)
    assert ut.pixel_aspect(hd) == Fraction(144, 100)

    # mode 15 = 汎用。aw/ah の比率ワードがドット比
    hd = make_header(type=MachineType.GP, mode=15, aw=36, ah=25)
    assert ut.pixel_aspect(hd) == Fraction(144, 100)


def test_pixel_aspect_msx_flags():
    # MY: 縦2倍拡大が必要 = ドット比は半分
    hd = make_header("/MM/MS8/MY/:", w=256, h=128)
    assert ut.pixel_aspect(hd) == Fraction(2, 3)
    # MHY: 縦512/424倍補正
    hd = make_header("/MM/MHY/:", w=256, h=256)
    assert ut.pixel_aspect(hd) == Fraction(4, 3) * Fraction(424, 512)


def test_parse_author_with_slash():
    # 実物にあった形: 著者名に日付の "/" が入っている
    ext = ut.parse_extension_header(
        "/MM/AU【空人】Version 0.10 by AQUA 05/16 1993./XY00000000/:"
    )
    assert ext.author == "【空人】Version 0.10 by AQUA 05/16 1993."
    assert (ext.x, ext.y) == (0, 0)
