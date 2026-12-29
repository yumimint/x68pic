import enum
import io
from collections import namedtuple
from collections.abc import Callable, Sequence
from typing import Any, BinaryIO

import numpy as np
from PIL import Image

from x68pic.tools import BitStream, Dither, decode_color, encode_color


class PicError(Exception):
    pass


class PicFormatError(PicError):
    pass


class MachineType(enum.Enum):
    X68 = 0
    PC88VA = 1
    FMTOWNS = 2
    MAC = 3
    GP = 15  # general purpose


IMG = Image.Image | np.ndarray

# 壊れたヘッダで巨大な配列を確保しないための上限 (8192x8192)
MAX_PIXELS = 64 * 1024 * 1024
# コメントとして読み込む最大バイト数
MAX_COMMENT_BYTES = 1024 * 1024
PICHeader = namedtuple(
    "PICHeader", "comment mode type bpp width height sx sy aw ah pal_bits"
)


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
        raise PicFormatError(
            f"ExLZ decompressed size {len(out)} != header {orig_size}"
        )
    return bytes(out)


def _unwrap_exlz(buf: BinaryIO | bytes) -> BinaryIO | bytes:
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


def header(buf: BinaryIO | bytes) -> PICHeader:
    """PICファイルのヘッダだけを読み出します。ExLZ圧縮にも対応します。"""
    try:
        return _read_header(BitStream(_unwrap_exlz(buf)))
    except EOFError as e:
        raise PicFormatError(str(e)) from e


def decode(
    buf: BinaryIO | bytes,
    type: str | None = "pil",
    aux_out: dict[str, Any] | None = None,
    *,
    progress: Callable[[np.ndarray, int], None] | None = None,
    progress_step: int | None = None,
    partial: bool = False,
) -> IMG | None:
    """
    PIC画像ファイルをデコードします

    :param buf: PICファイル
    :param type: 出力形式

        - "pil" Pillow (デフォルト)
        - "bgr" NumPy (OpenCV)
        - "rgb" NumPy
        - 任意の"rgb"の並び替え NumPy
        - None 画像を返さず、読み飛ばしと aux_out の取得だけ行う

    :param aux_out: 補助出力。header / pixel / pal / pal_format / format /
        read_bits が入ります
    :param progress: デコード途中の (ピクセル配列, 処理済みピクセル数) を
        受け取るコールバック。lightning のような逐次表示用です。
        配列は書き換え続けるので、保持する場合はコピーしてください
    :param progress_step: progress を呼ぶ間隔（ピクセル数）。
        未指定なら画像の横幅ごと
    :param partial: True なら、途中で切れているPICでも読めたところまで
        デコードして返す（残りは0）。aux_out["truncated"] が True になる

    :returns: デコードされた画像 (NumPy or Pillow Image)
    """
    order = "rgb"
    if type is not None:
        if isinstance(type, str) and sorted(type) == ["b", "g", "r"]:
            order = type
        elif type != "pil":
            raise ValueError(f"{type} is not a valid type")

    bs = BitStream(_unwrap_exlz(buf))
    aux_out = aux_out if aux_out is not None else {}
    try:
        hd = _read_header(bs)
        hd_size = bs.size
        aux_out["header"] = hd
        pixel, format, pal, pal_format = _decode_body(
            hd,
            bs,
            aux_out,
            progress=progress,
            progress_step=progress_step,
            partial=partial,
        )
    except EOFError as e:
        raise PicFormatError(str(e)) from e
    aux_out["read_bits"] = (hd_size, bs.size - hd_size)

    if type is None:
        return None

    im: IMG
    if type == "pil":
        if pal is None:
            im = Image.fromarray(decode_color(pixel, format, order="rgb"), mode="RGB")
        else:
            im = Image.fromarray(pixel, mode="P")
            clut = decode_color(pal, pal_format, order="rgb")
            im.putpalette(clut[0].flat)
    else:  # NumPy
        if pal is None:
            im = decode_color(pixel, format, order=order)
        else:
            clut = decode_color(pal, pal_format, order=order)
            im = clut[0][pixel]

    return im


def _decode_body(hd, bs, aux_out, *, progress=None, progress_step=None, partial=False):
    dtype = np.uint8 if hd.bpp <= 8 else (np.uint16 if hd.bpp <= 16 else np.uint32)
    pixel = np.zeros((hd.height, hd.width), dtype=dtype)

    format = _FORMATS[hd.type][hd.bpp]

    if format == "index":
        # パレットを読み出す
        m = hd.pal_bits or 0
        n = (m * 3) or 16
        pal_format = "g5r5b5i1" if m == 0 else f"g{m}r{m}b{m}"
        pal = np.zeros(1 << hd.bpp, dtype=np.uint32)
        aux_out["pal"] = pal
        aux_out["pal_format"] = pal_format
    else:
        pal, pal_format = None, None

    aux_out["truncated"] = False
    try:
        if pal is not None:
            for i in range(len(pal)):
                pal[i] = bs.read(n)
        _decode_pixel(
            pixel,
            bs.read,
            _ColorIO("r", hd.bpp, bs.read),
            progress=progress,
            progress_step=progress_step,
        )
    except EOFError:
        if not partial:
            raise
        # 途中で切れている。読めたところまでで返す
        aux_out["truncated"] = True

    if hd.type == MachineType.PC88VA:
        # PC-88VAの「一見64K色、実は256色」モード
        mode2 = bool(hd.mode & 2 and hd.bpp == 16)
        if mode2:
            pixel = pixel.astype("<u2").view(dtype=np.uint8)
            pixel = pixel.reshape((hd.height * 2, hd.width))
            format = _FORMATS[hd.type][8]

        if hd.bpp == 8 or mode2:
            # パレットを作ってインデックスカラーにしちゃう
            pal = np.array(range(256), dtype=np.uint8)
            pal_format = format
            format = "index"

    aux_out["pixel"] = pixel
    aux_out["pal"] = pal
    aux_out["pal_format"] = pal_format
    aux_out["format"] = format

    return pixel, format, pal, pal_format


def encode(
    buf: BinaryIO,
    im: IMG,
    order: str | None = None,
    pal: Sequence[int] | None = None,
    *,
    bpp: int | None = None,
    comment: str | bytes | None = None,
    type: MachineType | int | None = None,
    mode: int | None = None,
    dither: Dither | None = None,
    pal_bits: int = 0,
):
    """画像をPIC形式でエンコードします

    :param buf: 出力ファイル
    :param im: 入力画像 (NumPy or Pillow)
    :param order: 入力画像(NumPy)のRGB順。未指定なら "bgr"（OpenCV互換）。
        Pillow画像では常に "rgb" として扱います
    :keyword pal: パレット (Pillow の getpalette と同形式)
    :keyword bpp: 出力ビット数

        4, 8, 12, 15, 16, 24 の何れかを設定できます。
        ダイレクトカラーのデフォルトは 15
        インデックスカラーなら 4 か 8 を内部で判定

    :keyword dither: ディザリングを適用するか
    :keyword type: 機種タイプ

        未指定ならbppから決定されます。
        X68000が優先されるためPC-88VAの16bitを使いたい等のケースで指定します。

        15/16bit正方(1:1)を扱うケースではアスペクト情報を有する `MachineType.GP` を指定するとよいでしょう。

    :param mode: モード指定
    :param pal: パレットデータ
        [r0, g0, b0, r1, g1, b1, ...]

    :param pal_bits: パレットビット長 n。機種タイプGPのインデックスカラー
        でのみ指定できます（未指定なら 5）

        色コードとの関係は次の通り
        ````
        n == 0 : "g5r5b5i1"
        n > 0 : f"g{n}r{n}b{n}"
        ````

    """
    # 引数の検証（変換や書き込みの前に済ませる）
    if mode is not None and not 0 <= mode <= 15:
        raise ValueError(f"mode must be between 0 and 15, {mode} given")
    if not 0 <= pal_bits <= 8:
        raise ValueError(f"pal_bits must be between 0 and 8, {pal_bits} given")
    if dither is not None and not isinstance(dither, Dither):
        raise ValueError(f"{dither!r} is not a valid dither")
    _validate_comment(comment)

    # 画像の正規化
    im, pal, order = _regulate_image(im, pal, order)
    height, width = im.shape[:2]
    if width > 0xFFFF or height > 0xFFFF:
        raise ValueError(f"image size {width}x{height} exceeds PIC header limits")

    # bpp選定
    if bpp is None:
        if pal is None:
            bpp = 15
        else:
            n = int(im.max()).bit_length()
            if n > 8:
                raise ValueError(f"{n}bit index is not a valid depth")
            bpp = 4 if n <= 4 else 8

    # 機種type選定
    if type is None:
        for mtype, md in _FORMATS.items():
            if bpp in md:
                type = mtype
                break
        else:
            raise ValueError(f"{bpp} is not a valid bpp")
    else:
        if isinstance(type, int) and not isinstance(type, MachineType):
            type = MachineType(type)
        if not isinstance(type, MachineType):
            raise TypeError("type must be MachineType or int")
        if bpp not in _FORMATS[type]:
            raise ValueError(f"{bpp} is not a valid bpp for {type.name}")

    # pal_bits はGPのインデックスカラーでのみヘッダに保存される。
    # それ以外で指定されると読めないファイルになるので弾く。
    if _FORMATS[type][bpp] == "index" and type == MachineType.GP:
        if pal_bits == 0:
            # apicg.r はpal_bits==0 をx68k ネイティブとして扱うが、
            # OPTPiXでは壊れたファイル認定されてしまう。
            # それはそうと、OPTPiXってGORRYさん作だったのですね。
            # どうりでPICもサポートされていたわけだ。:)
            # バージョン情報ダイアログにスタッフロールが隠ているのを今頃(2026)気づきました。
            pal_bits = 5
    elif pal_bits != 0:
        raise ValueError("pal_bits is only valid for GP indexed color")

    # ピクセルとパレットをPIC用コードへ変換
    pal_format = "g5r5b5i1" if pal_bits == 0 else f"g{pal_bits}r{pal_bits}b{pal_bits}"

    pixel, pal = _to_pic_code(
        im, order, pal, bpp, _FORMATS[type][bpp], dither, pal_format
    )

    height, width = pixel.shape

    # PC-88VAの「一見64K色、実は256色」モード
    if mode is not None and mode & 2 and type == MachineType.PC88VA and bpp == 8:
        if height & 1:  # 縦ライン数を偶数に保障
            pixel = np.vstack([pixel, np.zeros((1, width), dtype=np.uint8)])
            height += 1
        height //= 2
        # バイト列をそのまま16bit列として見る。奇数幅でも通るよう平坦化する
        pixel = (
            np.ascontiguousarray(pixel, dtype=np.uint8)
            .reshape(-1)
            .view(dtype="<u2")
            .reshape((height, width))
        )
        bpp = 16

    # -------- エンコード開始 --------

    bs = BitStream(buf)

    # ヘッダを書き込む
    header_bytes = new_header(
        bpp=bpp,
        width=width,
        height=height,
        type=type,
        mode=mode or 0,
        comment=comment,
        pal_bits=pal_bits if type == MachineType.GP and pal is not None else None,
    )
    bs.write_bytes(header_bytes)

    # パレットを書き込む
    if pal is not None:
        if len(pal) != 1 << bpp:
            raise ValueError("palette length does not match bpp")
        n = (pal_bits * 3) or 16
        for code in pal:
            bs.write(n, int(code))

    # ピクセルをエンコードして書き込む
    _encode_pixel(pixel, bs.write, _ColorIO("w", bpp, bs.write))

    bs.flush()


def _validate_comment(comment: str | bytes | None) -> bytes:
    """コメントをヘッダに書けるバイト列へ変換して返す。"""
    if comment is None:
        return b""
    if isinstance(comment, str):
        # header() が surrogateescape で読んだコメントを書き戻せるようにする
        data = comment.encode(encoding="ShiftJIS", errors="surrogateescape")
    elif isinstance(comment, (bytes, bytearray)):
        data = bytes(comment)
    else:
        raise TypeError("comment must be str, bytes or None")
    if b"\x1a" in data or b"\x00" in data:
        raise ValueError("comment must not contain 0x1a or 0x00")
    return data


def _regulate_image(im: IMG, pal, order):
    if isinstance(im, np.ndarray):
        if im.dtype != np.uint8:
            raise ValueError("image must be uint8")
        order = order or "bgr"
    elif isinstance(im, Image.Image):
        if im.mode == "P":
            pal = im.getpalette()
            if pal is None:
                raise ValueError("Indexed color images require a palette")
        else:
            # グレースケール・RGBA・CMYK等はRGBへ変換してから扱う
            im = im.convert("RGB")
        im = np.asarray(im)
        order = "rgb"
    else:
        raise TypeError("image must be Pillow or NumPy image")

    if sorted(order) != ["b", "g", "r"]:
        raise ValueError(f"{order!r} is not a valid RGB order")
    if im.ndim not in (2, 3) or 0 in im.shape:
        raise ValueError(f"invalid image shape: {im.shape}")
    if im.ndim == 2 and pal is None:
        raise ValueError("Indexed color images require a palette")
    if im.ndim == 3:
        if im.shape[2] != 3:
            raise ValueError("image must have 3 channels")
        if pal is not None:
            raise ValueError("Palette is not needed")
    if pal is not None:
        pal = list(pal)
        if len(pal) % 3 or not pal:
            raise ValueError("palette must be [r, g, b, ...] triplets")
        if any(not 0 <= int(v) <= 255 for v in pal):
            raise ValueError("palette values must be between 0 and 255")

    return im, pal, order


def split_pic(buf: BinaryIO | bytes) -> tuple[bytes, bytes]:
    """
    PICファイルをヘッダと本体に分割します

    :param buf: PICファイル

    :return: ヘッダと本体の bytes のタプル

    Examples
    --------
        ```
        with open("input.pic", "rb") as f:
            head, body = x68pic.split_pic(f)
        meta = x68pic.header(head)._asdict()
        meta["comment"] = "/MM/XSS:恵美ちゃんカワイイよエミちゃん(*´ω｀*)"
        with open("output.pic", "wb") as f:
            f.write(x68pic.new_header(**meta) + body)
        ```
    """

    # seekできないストリームでも使えるよう、まず全部読み込む
    if isinstance(buf, (bytes, bytearray, memoryview)):
        data = bytes(buf)
    else:
        data = buf.read()
    if data[:4] == b"ExLZ":
        data = exlz_decompress(data)

    # デコードしてサイズを特定
    info: dict[str, Any] = {}
    decode(data, None, aux_out=info)
    head, body = info["read_bits"]

    return data[: head // 8], data[head // 8 : head // 8 + (body + 7) // 8]


#############################################################################

# 機種毎のbppとピクセルフォーマットの関係を定義する
_FORMATS: dict[MachineType, dict] = {
    # bppから機種を選定するときの優先順
    MachineType.X68: {
        4: "index",
        8: "index",
        15: "g5r5b5",
        16: "g5r5b5i1",
    },
    MachineType.GP: {
        4: "index",
        8: "index",
        12: "g4r4b4",
        15: "g5r5b5",
        16: "g5r5b5i1",
        24: "g8r8b8",
    },
    MachineType.PC88VA: {
        8: "g3r3b2",
        12: "g4r4b4",
        16: "g6r5b5",
    },
    MachineType.FMTOWNS: {
        15: "g5r5b5",
    },
    MachineType.MAC: {
        15: "r5g5b5",
    },
}


def _ColorIO(mode: str, bpp: int, bit_io: Callable) -> Callable:
    """色I/O関数を取得します

    :param mode: モード "r" or "w"
    :param bpp: 色のビット長
    :param bit_io: ビット読み書き関数

    :return:  色I/O関数
    """
    if bpp >= 12:
        cc = _ColorCache()
        if mode == "r":

            def read_with_cache() -> int:
                if bit_io(1):
                    c = cc.get(bit_io(7))
                else:
                    c = cc.put(bit_io(bpp))
                return c

            return read_with_cache
        else:

            def write_with_cache(color):
                color = int(color)
                i = cc.find(color)
                if i >= 0:
                    cc.get(i)
                    bit_io(1, 1)
                    bit_io(7, i)
                else:
                    cc.put(color)
                    bit_io(1, 0)
                    bit_io(bpp, color)

            return write_with_cache
    else:
        if mode == "r":

            def read_raw() -> int:
                return bit_io(bpp)

            return read_raw
        else:

            def write_raw(color):
                color = int(color)
                bit_io(bpp, color)

            return write_raw


class _ColorCache:
    def __init__(self):
        self.table = [self.node() for i in range(128)]
        self.color_p = self.table[0]  # 最新色を指す
        for i, p in enumerate(self.table):
            p.color = 0
            p.idx = i
            p.prev = self.table[(i + 1) & 127]
            p.next = self.table[i - 1]
        # find() 用の索引。初期状態は全ノードが色0なので集合で持つ
        self._index: dict[int, set[int]] = {0: set(range(128))}

    def __del__(self):
        # 循環参照を解消
        for p in getattr(self, "table", []):
            p.next = p.prev = None
        self.color_p = None
        self.table = []

    def get(self, idx: int) -> int:
        """キャッシュから色を取り出しその色が最新になるように更新する"""
        p = self.table[idx]
        if p != self.color_p:
            self.color_p = p.cut().insert(self.color_p)
        return p.color

    def put(self, color: int) -> int:
        """新しい色をキャッシュに登録"""
        self.color_p = self.color_p.prev  # ty: ignore[unresolved-attribute]
        old = self._index.get(self.color_p.color)
        if old is not None:
            old.discard(self.color_p.idx)
            if not old:
                del self._index[self.color_p.color]
        self.color_p.color = color
        self._index.setdefault(color, set()).add(self.color_p.idx)
        return color

    def find(self, color: int) -> int:
        indices = self._index.get(color)
        return next(iter(indices)) if indices else -1

    class node:
        def __init__(self):
            self.color = 0
            self.idx = 0

        def cut(self):
            self.next.prev = self.prev
            self.prev.next = self.next
            return self

        def insert(self, place):
            place.prev.next = self
            self.prev = place.prev
            place.prev = self
            self.next = place
            return self


def _encode_length(write_bit: Callable, x: int):
    bits = (x + 1).bit_length() - 1  # 2進数での桁数計算
    lead = (1 << bits) - 1
    write_bit(bits, lead ^ 1)
    write_bit(bits, x - lead)


def _decode_length(read_bit: Callable) -> int:
    bits = 0
    while True:
        bits += 1
        if read_bit(1) == 0:
            break
    x = read_bit(bits)
    x += (1 << bits) - 1
    return x


def _read_header(bs: BitStream) -> PICHeader:
    """BitStreamからPICのヘッダを読み出します

    :param bs: BitStream
    :return: PICH (namedtuple)
    ```
    """
    magic = bs.read_bytes(3)
    if magic == b"\xe5PI":
        # 削除ファイルの痕跡などで先頭に 0xE5 が付いたPICを救済する
        magic = b"PIC" if bs.read_bytes(1) == b"C" else b""
    if magic != b"PIC":
        raise PicFormatError("Magic not match")

    try:
        comment = bs.read_until(b"\x1a", limit=MAX_COMMENT_BYTES)
        dummy = bs.read_until(b"\x00", limit=MAX_COMMENT_BYTES)  # noqa: F841
    except ValueError as e:
        raise PicFormatError(str(e)) from e

    reserve = bs.read(8)  # noqa: F841
    mode = bs.read(4)
    type: int | MachineType = bs.read(4)
    try:
        type = MachineType(type)
    except ValueError as e:
        raise PicFormatError(str(e))
    bpp = bs.read(16)
    width = bs.read(16)
    height = bs.read(16)

    if bpp not in _FORMATS[type]:
        raise PicFormatError(f"{bpp} is unknown bpp on {type.name}")
    if width == 0 or height == 0:
        raise PicFormatError(f"invalid image size {width}x{height}")
    if width * height > MAX_PIXELS:
        raise PicFormatError(
            f"image size {width}x{height} exceeds limit of {MAX_PIXELS} pixels"
        )

    sx, sy = None, None
    aw, ah = None, None
    pal_bits = None
    if type == MachineType.GP:
        sx = bs.read(16)  # セーブ座標 Ｘ（－１指定でなし）
        sy = bs.read(16)  # セーブ座標 Ｙ（－１指定でなし）
        aw = bs.read(8)  # 本当の比率  横
        ah = bs.read(8)  # 本当の比率  縦
        if bpp in [4, 8]:
            pal_bits = bs.read(8)  # パレットのビット長 ( 256/16色の時のみ存在）
            if pal_bits > 8:
                raise PicFormatError(f"{pal_bits} is unknown pal_bits")

    comment_ = comment.decode(encoding="ShiftJIS", errors="surrogateescape")

    return PICHeader(comment_, mode, type, bpp, width, height, sx, sy, aw, ah, pal_bits)


def new_header(
    bpp: int,
    width: int,
    height: int,
    *,
    type: MachineType = MachineType.X68,
    mode: int = 0,
    comment: str | bytes | None = None,
    sx=None,
    sy=None,
    aw=None,
    ah=None,
    pal_bits=None,
) -> bytes:
    """
    PICファイルのヘッダブロックを作ります

    :rtype: bytes
    """
    if isinstance(type, int) and not isinstance(type, MachineType):
        type = MachineType(type)
    if not isinstance(type, MachineType):
        raise TypeError("type must be MachineType or int")
    if bpp not in _FORMATS[type]:
        raise ValueError(f"{bpp} is not a valid bpp for {type.name}")
    if not 1 <= width <= 0xFFFF or not 1 <= height <= 0xFFFF:
        raise ValueError(f"invalid image size {width}x{height}")
    if not 0 <= mode <= 15:
        raise ValueError(f"mode must be between 0 and 15, {mode} given")
    if type == MachineType.GP:
        for name, value, limit in (
            ("sx", sx, 0xFFFF),
            ("sy", sy, 0xFFFF),
            ("aw", aw, 0xFF),
            ("ah", ah, 0xFF),
        ):
            if value is not None and not 0 <= value <= limit:
                raise ValueError(f"{name} must be between 0 and {limit}")
        if aw == 0 or ah == 0:
            raise ValueError("aw and ah must be >= 1")
        if bpp in (4, 8):
            if pal_bits is not None and not 0 <= pal_bits <= 8:
                raise ValueError("pal_bits must be between 0 and 8")
        elif pal_bits:
            raise ValueError("pal_bits is only valid for GP indexed color")
    elif pal_bits:
        raise ValueError("pal_bits is only valid for GP indexed color")

    buf = io.BytesIO()
    bs = BitStream(buf)

    hd = b"PIC" + _validate_comment(comment)
    hd += b"\x1a"
    hd += b"\x00"  # 真のコメントの終わり
    hd += b"\x00"  # 予約
    bs.write_bytes(hd)

    bs.write(4, mode)  # bit 4..7 機種毎のモード
    bs.write(4, type.value)  # bit 0..3 機種タイプ
    bs.write(16, bpp)
    bs.write(16, width)
    bs.write(16, height)

    if type == MachineType.GP:
        bs.write(16, 0xFFFF if sx is None else sx)
        bs.write(16, 0xFFFF if sy is None else sy)
        bs.write(8, 1 if aw is None else aw)
        bs.write(8, 1 if ah is None else ah)
        if bpp in (4, 8):
            bs.write(8, 0 if pal_bits is None else pal_bits)

    bs.flush()

    return buf.getvalue()


def _decode_pixel(
    pixel: np.ndarray,
    read_bit: Callable,
    read_color: Callable,
    *,
    progress: Callable[[np.ndarray, int], None] | None = None,
    progress_step: int | None = None,
):
    """PIC圧縮データをピクセル配列にデコードします

    :param pixel: ピクセル配列
    :param read_bit: ビット読み出し関数
    :param read_color: 色読み出し関数
    :param progress: 途中経過を受け取るコールバック（逐次表示用）
    :param progress_step: progress を呼ぶ間隔（ピクセル数）
    """
    height, width = pixel.shape
    flat = pixel.reshape(-1)
    flag = bytearray(pixel.size)
    iend = pixel.size
    step = max(1, progress_step or width)
    next_progress = 0

    i = -1  # 開始座標(-1, 0)
    c = 0  # 色のスタートは0
    # 最初のピクセル色が0でない場合、空の区画(L=0)が現れる

    while i < iend:
        if progress is not None and i >= next_progress:
            progress(pixel, max(0, i + 1))
            while next_progress <= i:
                next_progress += step

        L = _decode_length(read_bit) - 1  # 区画のピクセル数
        start = i + 1
        end = min(iend, start + L)
        # 連鎖点（flag）で色が切り替わるので、そこを境に区間を埋める
        pos = start
        while pos < end:
            chained = flag.find(1, pos, end)
            if chained < 0:
                flat[pos:end] = c
                break
            flat[pos:chained] = c
            c = int(flat[chained])
            pos = chained + 1
        i = end

        if i >= iend:
            # 最終ピクセルまで描ききった
            break

        c = read_color()
        flat[i] = c

        if read_bit(1):
            y, x = divmod(i, width)
            while True:
                lr = read_bit(2)
                if lr == 0:
                    if not read_bit(1):
                        break
                    d = 2 if read_bit(1) else -2
                elif lr == 1:
                    d = -1
                elif lr == 2:
                    d = 0
                else:
                    d = 1
                y, x = y + 1, x + d
                # 破損データ対策。負インデックスで反対側に書かないよう明示的に見る
                if 0 <= x < width and y < height:
                    j = y * width + x
                    flat[j] = c
                    flag[j] = 1

    if progress is not None:
        progress(pixel, pixel.size)


def _encode_pixel(pixel: np.ndarray, write_bit: Callable, write_color: Callable):
    """ピクセルデータをPIC形式にエンコードします

    :param pixel: ピクセル配列
    :param write_bit: ビット書き込み関数
    :param write_color: 色書き込み関数
    """
    height, width = pixel.shape
    values = pixel.reshape(-1).tolist()
    flag = bytearray(len(values))

    # 変化点にフラグを立てる
    changes = []
    c = 0
    for i, pc in enumerate(values):
        if c != pc:
            c = pc
            flag[i] = 1
            changes.append(i)

    last = -1
    for i in changes:
        if not flag[i]:
            continue  # 連鎖で処理済み
        _encode_length(write_bit, i - last)
        last = i
        write_color(values[i])
        _encode_chain(write_bit, values, width, height, flag, i)

    _encode_length(write_bit, len(values) - last)


def _encode_chain(
    write_bit: Callable,
    values: list[int],
    width: int,
    height: int,
    flag: bytearray,
    i: int,
):
    c = values[i]
    starty, startx = divmod(i, width)
    chain = []

    y, x = starty + 1, startx
    while y < height:
        base = y * width
        for dx in (0, -1, 1, -2, 2):
            ix = x + dx
            if 0 <= ix < width and flag[base + ix] and values[base + ix] == c:
                chain.append(dx)
                x = ix
                y += 1
                break
        else:
            break

        # 連鎖が512(の倍数)ラインを超えないための制限
        if (y % 512) == 0:
            break

    if not chain:
        write_bit(1, 0)  # 連鎖ナシ
        return

    write_bit(1, 1)  # 連鎖あります

    chaincode = [
        # dxからコードを参照するリスト
        (2, 2),  # 0 中  10
        (2, 3),  # 1 右1 11
        (4, 3),  # 2 右2 00-11
        (4, 2),  # -2 左2 00-10
        (2, 1),  # -1 左1 01
    ]

    y, x = starty, startx
    for dx in chain:
        x += dx
        y += 1
        flag[y * width + x] = 0
        bits, code = chaincode[dx]
        write_bit(bits, code)
    write_bit(3, 0)  # 00-0 連鎖情報終わり


def _quantize(rgb: np.ndarray, bpp: int, dither: Dither | None):
    """RGB配列をインデックスカラーへ減色し (pixel, palette) を返す。"""
    colors = 1 << bpp
    image = Image.fromarray(rgb)
    if dither is None or dither is Dither.NONE:
        pim = image.convert("P", palette=Image.Palette.ADAPTIVE, colors=colors)
        return np.asarray(pim), pim.getpalette()

    if dither is Dither.FloydSteinberg:
        pim = image.quantize(colors=colors, dither=Image.Dither.FLOYDSTEINBERG)
        return np.asarray(pim), pim.getpalette()

    # Bayer: まずパレットを決め、しきい値で揺らしてから最近傍色へ割り当てる
    pim = image.quantize(colors=colors, dither=Image.Dither.NONE)
    palette = pim.getpalette()
    pal_rgb = np.array(palette[: colors * 3], dtype=np.float32).reshape(-1, 3)

    from x68pic.tools import bayer_matrix

    size = 4
    matrix = (bayer_matrix(size).astype(np.float32) + 0.5) / (size * size) - 0.5
    height, width = rgb.shape[:2]
    threshold = np.tile(matrix, (height // size + 1, width // size + 1))[:height, :width]
    # 量子化ステップの目安として色数から決める
    step = 255 / max(1, round(colors ** (1 / 3)) - 1)
    perturbed = rgb.astype(np.float32) + threshold[..., None] * step

    flat = perturbed.reshape(-1, 3)
    pixel = np.empty(len(flat), dtype=np.uint8)
    for start in range(0, len(flat), 8192):
        chunk = flat[start : start + 8192]
        distance = ((chunk[:, None, :] - pal_rgb[None, :, :]) ** 2).sum(axis=2)
        pixel[start : start + 8192] = np.argmin(distance, axis=1)
    return pixel.reshape(height, width), palette


def _to_pic_code(
    im: np.ndarray,
    order: str,
    pal: Sequence[int] | None,
    bpp: int,
    format: str,
    dither: Dither | None,
    pal_format: str,
) -> tuple[np.ndarray, list[int] | None]:
    """画像やパレットをPIC用コードへ変換します"""
    if format == "index":
        if pal is None:
            rgb = np.dstack(
                [
                    im[:, :, order.index("r")],
                    im[:, :, order.index("g")],
                    im[:, :, order.index("b")],
                ]
            )
            pixel, pal = _quantize(rgb, bpp, dither)
        elif int(im.max()) >= 1 << bpp:
            # PからPへconvertすると意図した通りに減色されなかったので一度RGBにする
            pal_im = np.array(pal, dtype=np.uint8).reshape((-1, 3))
            if int(im.max()) >= len(pal_im):
                raise ValueError("pixel index exceeds palette")
            pixel, pal = _quantize(pal_im[im], bpp, dither)
        else:
            pixel = im

        if pal is None:
            raise ValueError("Indexed color images require a palette")
        pal_code = _encode_palette(1 << bpp, pal_format, pal)
        return pixel, pal_code

    # ダイレクトカラー
    if pal:
        pal_im = np.array(pal, dtype=np.uint8).reshape((-1, 3))
        if int(im.max()) >= len(pal_im):
            raise ValueError("pixel index exceeds palette")
        clut = encode_color(pal_im, format, order="rgb")
        pixel = clut[im]
    else:
        pixel = encode_color(im, format, order=order, dither=dither)

    return pixel, None


def _encode_palette(n: int, pal_format: str, pal: Sequence[int]) -> list:
    """パレットをカラーコードのリストとしてエンコードします

    :param n: パレット長
    :param pal_format: カラーコードフォーマット
    :param pal: パレットデータ

            [r0, g0, b0, r1, g1, b1, ...]

    :rtype: list[int]
    :returns: カラーコードのリスト
    """
    if not isinstance(pal, list):
        pal = list(pal)

    rgb_array = np.array(pal[: n * 3], dtype=np.uint8).reshape((-1, 3))
    code_array = encode_color(rgb_array, pal_format, order="rgb")

    ls = list(map(int, code_array))
    ls.extend([0] * (n - len(ls)))

    return ls
