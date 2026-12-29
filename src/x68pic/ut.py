"""PIC関連ユーティリティ。

コメント領域に埋め込まれるPIC拡張ヘッダの解析と、それを踏まえた
アスペクト比（ドット比・表示比率）の判定を提供する。

拡張ヘッダの仕様は以下を参照した。
http://retropc.net/x68000/software/graphics/pic/picheader.htm

ファイル先頭が ``PIC/MM/`` で始まる場合（ヘッダの comment としては
``/MM/...``）に拡張ヘッダとみなす。フラグは ``/`` 区切りで順不同、
``:`` の後ろは自由コメントになる。

例::

    >>> from x68pic import ut
    >>> ext = ut.parse_extension_header("/MM/XSS/:正方形モード")
    >>> ext.x68_screen
    'S'
"""

from dataclasses import dataclass, field
from fractions import Fraction

from x68pic.impl import MachineType, PICHeader

__all__ = [
    "ExtensionHeader",
    "display_aspect",
    "is_square_pixel",
    "parse_extension_header",
    "pixel_aspect",
]


@dataclass(frozen=True)
class ExtensionHeader:
    """PIC拡張ヘッダの解析結果。無いフラグはデフォルト値になる。"""

    # XY: セーブされた矩形の左上座標。無い時は (0, 0)
    x: int = 0
    y: int = 0
    # MK: 縦横2倍拡大 / MY: 縦2倍拡大 / MHY: 縦方向補正拡大 (512/424倍)
    mk: bool = False
    my: bool = False
    mhy: bool = False
    # MS: MSXの表示スクリーンモード。無い時は '8'
    msx_screen_mode: str = "8"
    # XS: X68000の画面モード。'N'=512x512, 'S'=768x512（正方形モード）
    x68_screen: str = "N"
    # XF: 解像度。'H'=31kHz, 'L'=15kHz
    x68_freq: str = "H"
    # AU: 著者名
    author: str | None = None
    # ':' の後ろの自由コメント
    comment: str = ""
    # 未知のフラグ（将来の拡張用）。そのまま保持する
    unknown_flags: tuple[str, ...] = field(default=())

    @property
    def is_square_mode(self) -> bool:
        """768x512モード（ドットがほぼ正方形）かどうか。"""
        return self.x68_screen == "S"


def _looks_like_flag(flag: str) -> bool:
    """既知フラグの形をしているか（AU著者名の続きとの判別用）。"""
    return (
        flag in ("MK", "MY", "MHY")
        or (flag.startswith("XY") and len(flag) == 10 and flag[2:].isdigit())
        or (flag.startswith(("MS", "XS", "XF", "AU")) and len(flag) == 3)
    )


def parse_extension_header(comment: str | bytes | None) -> ExtensionHeader | None:
    """PICヘッダの comment から拡張ヘッダを解析する。

    拡張ヘッダでなければ None を返す。``PIC/MM/...`` の形でも
    comment そのままの ``/MM/...`` の形でも受け付ける。
    """
    if comment is None:
        return None
    if isinstance(comment, (bytes, bytearray)):
        text = bytes(comment).decode("ShiftJIS", errors="surrogateescape")
    else:
        text = comment
    text = text.removeprefix("PIC")
    if not text.startswith("/MM/"):
        return None
    rest = text[4:]

    # ':' の後ろは自由コメント。ただし AU の著者名に ':' は入らない前提
    flags_part, sep, free_comment = rest.partition(":")

    values: dict = {"comment": free_comment if sep else ""}
    unknown: list[str] = []
    for flag in flags_part.split("/"):
        if not flag:
            continue
        if flag.startswith("XY") and len(flag) == 10 and flag[2:].isdigit():
            values["x"] = int(flag[2:6])
            values["y"] = int(flag[6:10])
        elif flag == "MK":
            values["mk"] = True
        elif flag == "MY":
            values["my"] = True
        elif flag == "MHY":
            values["mhy"] = True
        elif flag.startswith("MS") and len(flag) == 3:
            values["msx_screen_mode"] = flag[2]
        elif flag.startswith("XS") and len(flag) == 3 and flag[2] in "NS":
            values["x68_screen"] = flag[2]
        elif flag.startswith("XF") and len(flag) == 3 and flag[2] in "HL":
            values["x68_freq"] = flag[2]
        elif flag.startswith("AU"):
            values["author"] = flag[2:]
        elif "author" in values and not _looks_like_flag(flag):
            # 著者名に日付の "/" などが入っている場合の続き
            values["author"] += "/" + flag
        else:
            unknown.append(flag)
    values["unknown_flags"] = tuple(unknown)
    return ExtensionHeader(**values)


# X68000のドット比（横/縦）。拡張ヘッダ仕様書の実測推定値。
# 512x512モード: 31kHzで1.44、15kHzで1.28
# 768x512モード: 31kHzで0.96。15kHzは512モードと同じ比率で縮むと仮定した推定
_X68_DOT_ASPECT = {
    ("N", "H"): Fraction(144, 100),
    ("N", "L"): Fraction(128, 100),
    ("S", "H"): Fraction(96, 100),
    ("S", "L"): Fraction(96, 100) * Fraction(128, 144),
}


def pixel_aspect(header: PICHeader) -> Fraction:
    """1ドットの縦横比（横/縦）を返す。1なら正方形ドット。

    判定材料は優先順に、GPヘッダの aw/ah、PIC拡張ヘッダ
    （XS/XF/MS/MK/MY/MHY）、機種タイプと解像度からの推定。
    """
    ext = parse_extension_header(header.comment)

    # GP形式は aw/ah にドット比（本当の比率）が入る。デフォルト1:1は正方ドット
    if header.type is MachineType.GP and header.aw and header.ah:
        return Fraction(header.aw, header.ah)

    # MSX由来のフラグがある場合
    if ext is not None and (ext.mk or ext.my or ext.mhy):
        # スクリーンモード7は512x256、8は256x256。4:3画面に表示される
        aspect = {
            "7": Fraction(2, 3),
            "8": Fraction(4, 3),
        }.get(ext.msx_screen_mode, Fraction(1))
        if ext.my:
            aspect /= 2
        if ext.mhy:
            aspect *= Fraction(424, 512)
        return aspect

    if header.type is MachineType.X68:
        if ext is not None:
            screen, freq = ext.x68_screen, ext.x68_freq
        else:
            # 拡張ヘッダが無い場合の推定:
            # 16色は768x512モード強制、横512超も768x512モードのはず
            screen = "S" if header.bpp == 4 or header.width > 512 else "N"
            freq = "H"
        return _X68_DOT_ASPECT[(screen, freq)]

    if header.type is MachineType.PC88VA:
        # 640x400を4:3画面に表示する想定
        if (header.width, header.height) == (640, 400):
            return Fraction(5, 6)
        return Fraction(1)

    # FM TOWNS / Mac / GP(aw,ah無し) は正方形ドットとみなす
    return Fraction(1)


def display_aspect(header: PICHeader) -> Fraction:
    """画像全体の表示アスペクト比（横/縦）を返す。"""
    return Fraction(header.width, header.height) * pixel_aspect(header)


def is_square_pixel(header: PICHeader, *, tolerance: float = 0.05) -> bool:
    """ドットが（ほぼ）正方形かどうか。

    768x512モードのドット比0.96は「ほぼ正方形」として True になる。
    """
    return abs(float(pixel_aspect(header)) - 1.0) <= tolerance
