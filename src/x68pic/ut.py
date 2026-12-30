"""PIC関連ユーティリティ。

コメント領域に埋め込まれるPIC拡張ヘッダの解析と、それを踏まえた
アスペクト比（ドット比・表示比率）の判定を提供する。
ExLZ圧縮（PICとしてはイレギュラーな形式）の展開もここに置く。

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

import io
from dataclasses import dataclass, field
from fractions import Fraction
from typing import BinaryIO

from x68pic.impl import MachineType, PicFormatError, PICHeader

__all__ = [
    "ExtensionHeader",
    "display_aspect",
    "exlz_decompress",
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

    判定材料は優先順に、GP（統一拡張PIC）の mode と aw/ah、
    PIC拡張ヘッダ（XS/XF/MS/MK/MY/MHY）、機種タイプと解像度からの推定。
    """
    ext = parse_extension_header(header.comment)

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

    # GP（統一拡張PIC）は mode でドット比が決まる (APICG.r のソースより):
    # mode 0 = 1:1 (正方ドット)、mode 1 = X68K、mode 15 = 汎用で
    # aw/ah の比率ワードが意味を持つ (APICG 自身は比率ワード未使用)
    if header.type is MachineType.GP:
        if header.mode == 0:
            return Fraction(1)
        if header.mode == 1:
            return _X68_DOT_ASPECT[("N", "H")]
        if header.aw and header.ah:
            return Fraction(header.aw, header.ah)
        return Fraction(1)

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


def exlz_decompress(data: bytes) -> bytes:
    """ExLZ形式のデータを展開します。

    ExLZは Final Max-Speed (SxT) などで使われた圧縮形式で、
    PICファイルが丸ごと圧縮されていることがあります。
    ヘッダは ``ExLZ`` + 2バイト + 展開後サイズ(BE32) + 圧縮サイズ(BE32)。
    展開ルーチンはディスク同梱の ExLZz.X を解析して移植しました。
    """
    if len(data) < 14 or data[:4] != b"ExLZ":
        raise PicFormatError("not ExLZ data")
    orig_size = int.from_bytes(data[6:10], "big")
    comp_size = int.from_bytes(data[10:14], "big")
    src = data[14 : 14 + comp_size]
    if len(src) < comp_size:
        raise PicFormatError("truncated ExLZ data")
    if orig_size > 256 * 1024 * 1024:
        raise PicFormatError(f"ExLZ original size {orig_size} is too large")

    out = bytearray()
    pos = 0
    flag = 0
    nbits = 1  # 最初の getbit でフラグバイトを読み込む

    def getbit() -> int:
        nonlocal pos, flag, nbits
        nbits -= 1
        if nbits == 0:
            if pos >= len(src):
                raise PicFormatError("truncated ExLZ stream")
            flag = src[pos]
            pos += 1
            nbits = 8
        bit = flag >> 7
        flag = (flag << 1) & 0xFF
        return bit

    def nextbyte() -> int:
        nonlocal pos
        if pos >= len(src):
            raise PicFormatError("truncated ExLZ stream")
        b = src[pos]
        pos += 1
        return b

    def copy(offset: int, length: int):
        # offset は現在位置からの符号付き変位 (負)
        start = len(out) + offset
        if start < 0:
            raise PicFormatError("ExLZ copy offset out of range")
        for i in range(length):
            out.append(out[start + i])

    def addx(d5: int) -> int:
        # addx.b d5,d5 (X = 直前の getbit) 相当。d5 は 0xFF から始まる
        return ((d5 << 1) + getbit()) & 0xFF

    while True:
        if getbit():
            out.append(nextbyte())
            continue
        if not getbit():
            # 長さ2の短い一致
            if not getbit():
                b = nextbyte()
                if b == 0xFF:
                    break  # 終端
                copy(b - 0x100, 2)
            else:
                d5 = 0xFF
                for _ in range(3):
                    d5 = addx(d5)
                word = ((d5 << 8) | nextbyte()) - 0x100
                copy(word - 0x10000 if word >= 0x8000 else word, 2)
            continue
        # 長い一致: まず変位
        d5 = addx(0xFF)
        if getbit():
            word = (d5 << 8) | nextbyte()
            offset = word - 0x10000 if word >= 0x8000 else word
        else:
            d4 = 0x200
            for _ in range(3):
                if getbit():
                    break
                d5 = addx(d5)
                d4 *= 2
            word = (((d5 << 8) | nextbyte()) - d4) & 0xFFFF
            offset = word - 0x10000 if word >= 0x8000 else word
        # 長さ: ユーナリ符号 + 拡張
        if getbit():
            length = 3
        elif getbit():
            length = 4
        elif getbit():
            length = 5
        elif getbit():
            length = 6
        elif not getbit():
            if getbit():
                length = nextbyte() + 0x11
            else:
                d0 = 0
                for _ in range(3):
                    d0 = (d0 << 1) | getbit()
                length = 9 + d0
        elif not getbit():
            length = 7
        else:
            length = 8
        copy(offset, length)
        if len(out) > orig_size:
            raise PicFormatError("ExLZ decompressed size exceeds header")

    if len(out) != orig_size:
        raise PicFormatError(f"ExLZ decompressed size {len(out)} != header {orig_size}")
    return bytes(out)


def unwrap_exlz(buf: BinaryIO | bytes) -> BinaryIO | bytes:
    """ExLZで圧縮されていたら展開した bytes を、そうでなければ入力を返す。"""

    if isinstance(buf, (bytes, bytearray)):
        return exlz_decompress(bytes(buf)) if buf[:4] == b"ExLZ" else buf
    try:
        pos = buf.tell()
        magic = buf.read(4)
        if magic == b"ExLZ":
            return exlz_decompress(magic + buf.read())
        buf.seek(pos)
        return buf
    except (OSError, AttributeError):
        data = buf.read()
        return exlz_decompress(data) if data[:4] == b"ExLZ" else io.BytesIO(data)
