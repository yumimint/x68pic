"""x68pic-lightning: 稲妻が走る簡易PICビューア。"""

import sys
import time
from argparse import ArgumentParser, ArgumentTypeError
from collections.abc import Iterable
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # OpenCVは任意依存
    cv2 = None  # type: ignore[assignment]

import x68pic
from x68pic.impl import _FORMATS
from x68pic.tools import decode_color


class Escape(Exception):
    pass


class WindowClosed(Escape):
    pass


WINNAME = "x68pic-lightning"


def imshow(im):
    cv2.imshow(WINNAME, im)
    return waitKey()


def setWindowTitle(s: str):
    cv2.setWindowTitle(WINNAME, WINNAME + f": {s}")


def waitKey(msec=1):
    key = cv2.waitKey(msec)
    # 一見するとキーを待つだけの簡単な関数、しかしその正体は！
    # cv2.imshowを影で支える縁の下の力持ちなのです。
    if key == 27:
        raise Escape
    if cv2.getWindowProperty(WINNAME, cv2.WND_PROP_VISIBLE) < 1:
        raise WindowClosed
    return key


def pause(duration: float | str | None):
    # duration=="unset" --pause未指定 (ポーズしない)
    # duration==None --pause 引数無し (時間無制限)
    key = -1
    if duration is None:
        while True:
            key = waitKey()
            if key > 0:
                break
            time.sleep(0.1)
    elif isinstance(duration, float):
        expiry = time.time() + duration
        while time.time() < expiry:
            key = waitKey()
            if key > 0:
                break
            time.sleep(0.1)
    return key


class decode_with_show:
    """デコードの途中経過を逐次表示しながらPICを読む。"""

    def __init__(self, step: float):
        self.step = step
        self.aux: dict = {}
        self.skip = False
        self.pause = False
        self._clut: np.ndarray | None = None
        self._clut_ready = False
        self._next_show = 0

    def __call__(self, buf):
        self.aux = {}
        self.skip = False
        self.pause = False
        self._clut = None
        self._clut_ready = False
        self._next_show = 0
        image = x68pic.decode(
            buf,
            aux_out=self.aux,
            progress=self._on_progress,
            progress_step=1,
        )
        # 最終フレームは完成画像をそのまま出す（mode2や24bitも正しく表示される）
        rgb = np.asarray(image.convert("RGB"))
        imshow(rgb[:, :, ::-1])
        return image

    def _on_progress(self, pixel: np.ndarray, done: int):
        if self.skip or done >= pixel.size:
            return
        drawstep = max(1, int(pixel.shape[1] * self.step))
        if self._next_show == 0:
            self._next_show = drawstep
        if done < self._next_show:
            return
        self._next_show = done + drawstep
        if self.pause:
            while waitKey() <= 0:
                time.sleep(0.1)
            self.pause = False
            return
        self._show(pixel)

    def _make_clut(self) -> np.ndarray | None:
        hd = self.aux["header"]
        if hd.bpp > 16:
            return None
        format = _FORMATS[hd.type][hd.bpp]
        if format == "index":
            pal = self.aux["pal"]
            format = self.aux["pal_format"]
        else:
            pal = np.arange(1 << hd.bpp, dtype=np.uint32)
        return decode_color(pal, format, order="bgr")[0]

    def _show(self, pix: np.ndarray):
        if not self._clut_ready:
            self._clut = self._make_clut()
            self._clut_ready = True
        if self._clut is None:
            # 24bit: g8r8b8 コードをバイト列として見る
            b, r, g, _a = np.moveaxis(
                pix.view(dtype=np.uint8).reshape(pix.shape + (4,)), -1, 0
            )
            im = np.dstack([b, g, r])
        else:
            im = self._clut[pix]
        key = imshow(im)
        if key > 0:
            if key == ord("p"):
                self.pause = True
            else:
                self.skip = True


def collect_pic_paths(paths: Iterable[Path]) -> list[Path]:
    """ファイルとディレクトリから .pic（大文字含む）を集めてソートする。"""
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(
                p
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() == ".pic"
            )
        elif path.suffix.lower() == ".pic":
            found.append(path)
        else:
            print(f"skip (not a .pic file): {path}", file=sys.stderr)
    return sorted(found)


def str_to_step(s: str) -> float:
    try:
        value = float(s)
    except ValueError as e:
        raise ArgumentTypeError(e) from e
    if value < 0.1:
        raise ArgumentTypeError(f"step must be >= 0.1, {s} given")
    return value


def str_to_pause(s: str) -> float | str:
    # argparse は文字列の default にも type を適用するので、
    # --pause 未指定を表す "unset" はそのまま通す
    if s == "unset":
        return s
    try:
        value = float(s)
    except ValueError as e:
        raise ArgumentTypeError(e) from e
    if value <= 0:
        raise ArgumentTypeError(f"SEC must be > 0, {s} given")
    return value


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog="x68pic-lightning")
    parser.add_argument("path", type=Path, nargs="*")
    parser.add_argument(
        "--step",
        type=str_to_step,
        default=1,
        help="specify lines per frame (>= 0.1)",
    )
    parser.add_argument(
        "--pause",
        metavar="SEC",
        type=str_to_pause,
        default="unset",
        const=None,
        nargs="?",
        help="After the image is displayed, wait for key input for SEC seconds.",
    )
    return parser


def main(argv: list[str] | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if cv2 is None:
        print(
            "OpenCV is required: pip install 'x68pic[lightning]'",
            file=sys.stderr,
        )
        return 1
    if not args.path:
        parser.error("path is required")

    def view(path: Path):
        setWindowTitle(path.name)
        decode = decode_with_show(args.step)
        try:
            with path.open("rb") as f:
                decode(f)
            # マークキー(M)が押されたらpathを標準出力する
            if pause(args.pause) in [ord(c) for c in "Mm"]:
                # Windows環境でもLFに統一する (CRが邪魔になる)
                # x68pic-lightning.exe d:/emu/x68 --pause | xargs cp -pv --target-directory=.
                with open(
                    sys.stdout.fileno(),
                    mode=sys.stdout.mode,
                    buffering=1,
                    encoding=sys.stdout.encoding,
                    errors=sys.stdout.errors,
                    newline="\n",
                    closefd=False,
                ) as stdout:
                    print(str(path).replace("\\", "/"), file=stdout)
        except Escape:
            raise
        except Exception as e:  # noqa: BLE001 - 1枚壊れていても次へ進む
            print(f"{type(e).__name__}: {e}: {path!s}", file=sys.stderr)

    try:
        for pic in collect_pic_paths(args.path):
            view(pic)
    except Escape:
        return 0
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
