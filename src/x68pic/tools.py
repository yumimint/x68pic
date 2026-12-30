"""PIC以外にも使えそうなモノ"""

import enum
import io
from typing import BinaryIO

import numpy as np


class Dither(enum.Enum):
    NONE = 0
    Bayer = 1
    FloydSteinberg = 2


class BitStream:
    """ビット単位でのread/writeをおこなう

    ※ライフサイクル中にread/writeの混在はできません。

    :var size: 読み書きしたビット数
    """

    def __init__(self, buf: BinaryIO | bytes):
        if isinstance(buf, (bytes, bytearray, memoryview)):
            buf = io.BytesIO(bytes(buf))
        self.buf = buf
        self.size = 0
        self._acc = 0  # 未処理ビットを右詰めで保持する
        self._nbits = 0  # _acc に入っているビット数

    def write(self, bits: int, value: int):
        if bits < 0 or not 0 <= value < (1 << bits):
            raise ValueError(f"value {value} does not fit in {bits} bits")
        if bits == 0:
            return
        self.size += bits
        self._acc = (self._acc << bits) | value
        self._nbits += bits
        if self._nbits >= 8:
            nbytes = self._nbits >> 3
            shift = self._nbits - nbytes * 8
            chunk = self._acc >> shift
            self.buf.write(chunk.to_bytes(nbytes, "big"))
            self._acc &= (1 << shift) - 1
            self._nbits = shift

    def read(self, bits: int) -> int:
        if bits < 0:
            raise ValueError("bits must be >= 0")
        if bits == 0:
            return 0
        while self._nbits < bits:
            req_bytes = (bits - self._nbits + 7) >> 3
            blob = self.buf.read(req_bytes)
            if len(blob) != req_bytes:
                raise EOFError(f"Failed to read required {req_bytes} bytes.")
            self._acc = (self._acc << (req_bytes * 8)) | int.from_bytes(blob, "big")
            self._nbits += req_bytes * 8
        self.size += bits
        shift = self._nbits - bits
        value = self._acc >> shift
        self._acc &= (1 << shift) - 1
        self._nbits = shift
        return value

    def flush(self):
        """
        保留中のビット列をバッファへ書き出します
        """
        if self._nbits:
            self.write(8 - self._nbits, 0)
        self.buf.flush()

    def write_bytes(self, value: bytes):
        if self._nbits:
            raise ValueError("write_bytes requires byte alignment")
        written = self.buf.write(value)
        self.size += (len(value) if written is None else written) * 8

    def read_bytes(self, n: int) -> bytes:
        if self._nbits:
            raise ValueError("read_bytes requires byte alignment")
        if n < 0:
            raise ValueError("n must be >= 0")
        blob = self.buf.read(n)
        self.size += len(blob) * 8
        return blob

    def read_until(self, term: bytes, limit: int | None = None) -> bytes:
        """終端バイトが現れるまでバイト列を読み込む

        :param term: 終端バイト
        :param limit: 読み込む最大バイト数（超えたら ValueError）
        :return: 読み出したバイト列。終端(term)は含まない。
        :rtype: bytes
        :raises EOFError: 終端バイトが現れる前にEOFに達した場合
        """
        if len(term) != 1:
            raise ValueError("term must be a single byte")
        data = bytearray()
        while True:
            byte = self.read_bytes(1)
            if not byte:
                raise EOFError(f"terminator {term!r} not found before EOF")
            if byte == term:
                break
            data += byte
            if limit is not None and len(data) > limit:
                raise ValueError(f"data before {term!r} exceeds {limit} bytes")
        return bytes(data)


class ColorFormat(dict):
    """カラーコードのビットフィールドを扱うヘルパークラス

    チャネル文字をキーとするChannelの辞書(dict)です。

    :var order: チャネルの順序
    :var bits: 各チャネルのビット数
    """

    order: str
    bits: list[int]

    def __init__(self, format: str):
        """カラーフォーマットオブジェクトの初期化

        :param format: カラーフォーマット指定文字列

            各チャネルは 識別1字 + ビット数1字 で表現されます。

            (例) GRB順の12ビットカラー -> "g4r4b4"
        """
        if len(format) % 2 or not format:
            raise ValueError(f"invalid color format: {format!r}")
        self.order = format[::2]
        try:
            self.bits = list(map(int, format[1::2]))
        except ValueError:
            raise ValueError(f"invalid color format: {format!r}") from None
        if len(set(self.order)) != len(self.order) or any(
            bits <= 0 for bits in self.bits
        ):
            raise ValueError(f"invalid color format: {format!r}")
        shift = sum(self.bits)
        for ch, bits in zip(self.order, self.bits):
            mask = (1 << shift) - 1
            shift -= bits
            mask ^= (1 << shift) - 1
            self[ch] = self.Channel(mask, shift, bits)

    class Channel:
        """カラーコード中のチャネル/ビットフィールドを表現する"""

        def __init__(self, mask: int, shift: int, bits: int):
            self.mask = mask
            self.shift = shift
            self.bits = bits
            self.max = (1 << bits) - 1

        def get(self, v):
            return (v & self.mask) >> self.shift

        def put(self, v, inbits=8):
            if inbits >= self.bits:
                v = v >> (inbits - self.bits)
            else:
                v = v << (self.bits - inbits)
            return (v << self.shift) & self.mask


def decode_color(color: np.ndarray, format: str, *, order: str = "rgb") -> np.ndarray:
    """任意のカラーコードをNumPy画像へデコードします

    :param color: カラーコード
    :param format: 入力フォーマット (例: "g5r5b5i1")
    :param order: 出力のR,G,Bの順序 (デフォルト: "rgb")
    :return: デコードされたNumPy画像
    """
    _validate_order(order)
    colorf = ColorFormat(format)

    rgb = {ch: field.get(color) / field.max for ch, field in colorf.items()}

    # X68000の輝度ビット: 各チャネルは5bit値の2倍+i（6bit相当）になる
    if "i" in colorf:
        i = colorf["i"].get(color)
        for ch in "rgb":
            field = colorf[ch]
            rgb[ch] = ((field.get(color) << 1) | i) / (field.max * 2 + 1)

    a = np.dstack([rgb[ch] for ch in order])
    return np.rint(a * 255).astype(np.uint8)


def _validate_order(order: str):
    if not isinstance(order, str) or sorted(order) != ["b", "g", "r"]:
        raise ValueError(f"{order!r} is not a valid RGB order")


def encode_color(
    im: np.ndarray,
    format: str,
    *,
    order: str = "rgb",
    dither: Dither | None = None,
) -> np.ndarray:
    """NumPy画像を任意のカラーコードへエンコードします

    :param im: 入力画像 (np.ndarray)
    :param format: 出力フォーマット (例: "g5r5b5i1")
    :param order: 入力のR,G,Bの順序 (デフォルト: "rgb")
    :param dither: ディザリングを適用するかどうか (デフォルト: False)
    :return: エンコードされた画像

    Examples
    --------
        ```
        # NumPy画像をX68000/16bitのカラーコードへ変換
        pix = encode_color(cv2.imread("sample.png"), "g5r5b5i1", order="bgr")
        ```
    """
    if im.dtype != np.uint8:
        raise ValueError("image must be uint8")
    if im.ndim < 1 or im.shape[-1] != 3:
        raise ValueError("image must have 3 channels")
    _validate_order(order)
    if dither is not None and not isinstance(dither, Dither):
        raise ValueError(f"{dither!r} is not a valid dither")

    colorf = ColorFormat(format)
    if not set("rgb") <= set(colorf):
        raise ValueError(f"format {format!r} has no RGB channels")
    has_i = "i" in colorf

    bits = sum(colorf.bits)
    channels = np.moveaxis(im, -1, 0)
    rgb = {ch: channels[order.index(ch)] for ch in "rgb"}

    if dither is not None and dither is not Dither.NONE and bits < 24:
        # チャネル毎にビット数が違うケースを想定してグレイスケール版をチャネル毎に適用。
        # 輝度ビットがある場合は実効6bitとしてディザする。
        dither_funcs = {
            Dither.Bayer: bayer_dither_grayscale,
            Dither.FloydSteinberg: floyd_dither_grayscale,
        }
        f = dither_funcs[dither]
        for ch in "rgb":
            rgb[ch] = f(rgb[ch], colorf[ch].bits + (1 if has_i else 0))

    dtype = np.uint32 if bits > 16 else (np.uint16 if bits > 8 else np.uint8)

    if has_i:
        # X68000の輝度ビット: 各チャネル6bit値 (v<<1)|i に最も近くなるよう
        # v と共通の i を jointly 選ぶ。汎用的な関数にするつもりだったけれど
        # ココだけ例外です^^;
        weights = {"r": 0.299, "g": 0.587, "b": 0.114}
        target = {ch: np.rint(rgb[ch].astype(np.float32) * 63 / 255) for ch in "rgb"}
        best = None
        for i in (0, 1):
            fields = {}
            error = None
            for ch in "rgb":
                v = np.clip(np.rint((target[ch] - i) / 2), 0, colorf[ch].max)
                fields[ch] = v
                e = weights[ch] * (2 * v + i - target[ch]) ** 2
                error = e if error is None else error + e
            if best is None:
                best = (error, i, fields)
            else:
                better = error < best[0]
                fields = {ch: np.where(better, fields[ch], best[2][ch]) for ch in "rgb"}
                best = (
                    np.where(better, error, best[0]),
                    np.where(better, i, best[1]),
                    fields,
                )
        _, i_bit, fields = best
        c = i_bit.astype(dtype)  # ty: ignore[missing-union-attribute]
        for ch in "rgb":
            c = c | colorf[ch].put(fields[ch].astype(dtype), inbits=colorf[ch].bits)
        return c

    c = np.zeros(im.shape[:-1], dtype=dtype)
    for ch in "rgb":
        c = c | colorf[ch].put(rgb[ch].astype(dtype))
    return c


def floyd_dither_grayscale(image: np.ndarray, bits: int) -> np.ndarray:
    """8bitグレースケール画像を任意のビット数に量子化し、ディザリングを適用する

    :param image: 入力画像 (np.uint8, 2次元配列)
    :param bits: 目標ビット数 (1〜7)

    :rtype: np.ndarray
    :returns: 量子化・ディザリング後の画像 (0-255の範囲)
    """
    if image.dtype != np.uint8:
        raise ValueError("image must be uint8")
    if image.ndim != 2:
        raise ValueError("image must be grayscale (2D)")
    if not (1 <= bits <= 7):
        raise ValueError("bits must be between 1 and 7")

    # NumPyのスカラーアクセスは遅いのでリストで処理する
    rows = image.astype(np.float32).tolist()
    levels = 2**bits
    step = 255 / (levels - 1)
    h, w = image.shape

    for y in range(h):
        row = rows[y]
        next_row = rows[y + 1] if y + 1 < h else None
        for x in range(w):
            old_pixel = row[x]
            new_pixel = round(old_pixel / step) * step
            row[x] = new_pixel
            error = old_pixel - new_pixel
            if error == 0:
                continue
            if x + 1 < w:
                row[x + 1] += error * 7 / 16
            if next_row is not None:
                if x > 0:
                    next_row[x - 1] += error * 3 / 16
                next_row[x] += error * 5 / 16
                if x + 1 < w:
                    next_row[x + 1] += error * 1 / 16

    return np.clip(np.array(rows, dtype=np.float32), 0, 255).astype(np.uint8)


def bayer_dither_grayscale(image: np.ndarray, bits: int, size: int = 4) -> np.ndarray:
    """
    Bayer マトリクスを使った高速ディザリング（Ordered Dithering）

    :param image: 8bit グレースケール画像 (H, W)
    :param bits: 出力ビット数 (1〜7)
    :param size: Bayer マトリクスのサイズ（2, 4, 8）

        - 2：粗いがコントラスト強め
        - 4：一般的でバランス良い
        - 8：滑らかだがパターンが見えやすい
    """
    if image.dtype != np.uint8:
        raise ValueError("image must be uint8")
    if image.ndim != 2:
        raise ValueError("image must be grayscale (2D)")
    if not (1 <= bits <= 7):
        raise ValueError("bits must be between 1 and 7")

    if size not in (2, 4, 8):
        raise ValueError("size must be 2, 4, or 8")

    # Bayer マトリクス生成
    M = bayer_matrix(size).astype(np.float32)
    M = (M + 0.5) / (size * size)  # 0〜1 のしきい値に正規化

    H, W = image.shape

    # 画像サイズにタイル状に展開
    threshold = np.tile(M, (H // size + 1, W // size + 1))[:H, :W]

    # 量子化ステップ
    levels = 2**bits
    step = 255 / (levels - 1)

    # 正規化
    norm = image.astype(np.float32) / 255.0

    # しきい値比較
    dithered = np.floor(norm * (levels - 1) + threshold).clip(0, levels - 1)

    # 0〜255 に戻す
    return np.rint(dithered * step).astype(np.uint8)


def bayer_matrix(n):
    if n == 1:
        return np.array([[0]])
    prev = bayer_matrix(n // 2)
    t = prev * 4
    return np.block([[t + 0, t + 2], [t + 3, t + 1]])


def bayer_dither_color(image: np.ndarray, bits: int, size: int = 4) -> np.ndarray:
    """
    Bayer マトリクスを使ったカラー画像の高速ディザリング（Ordered Dithering）

    :param image: 入力画像 (H, W, 3) uint8
    :param bits: 出力ビット数 (1〜7)
    :param size: Bayer マトリクスのサイズ（2, 4, 8）
    """
    if image.dtype != np.uint8:
        raise ValueError("image must be uint8")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be color (H, W, 3)")
    if not (1 <= bits <= 7):
        raise ValueError("bits must be between 1 and 7")

    if size not in (2, 4, 8):
        raise ValueError("size must be 2, 4, or 8")

    M = bayer_matrix(size).astype(np.float32)
    M = (M + 0.5) / (size * size)  # 0〜1 のしきい値に正規化

    H, W, _ = image.shape

    # 画像サイズにタイル状に展開
    threshold = np.tile(M, (H // size + 1, W // size + 1))[:H, :W]

    # 量子化レベル
    levels = 2**bits
    step = 255 / (levels - 1)

    # 正規化
    norm = image.astype(np.float32) / 255.0

    # RGB 各チャンネルに同じ threshold を適用（Broadcast）
    dithered = np.floor(norm * (levels - 1) + threshold[..., None]).clip(0, levels - 1)

    # 0〜255 に戻す
    return np.rint(dithered * step).astype(np.uint8)
