"""x68pic コマンド: PICと各種画像形式の相互変換。"""

import functools
import io
import math
import re
import sys
import time
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from pathlib import Path

from PIL import Image, ImageGrab

from x68pic import Dither, MachineType, PicError, __version__, decode, encode
from x68pic.cli.batch import convert_batch


def str_to_type(s: str) -> MachineType:
    try:
        return MachineType(int(s))
    except ValueError as e:
        raise ArgumentTypeError(e) from e


def str_to_dither(s: str) -> Dither:
    try:
        return Dither(int(s))
    except ValueError as e:
        raise ArgumentTypeError(e) from e


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog="x68pic")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "input", type=Path, help="if - specified, grab image from clipboard."
    )
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        help="output directory for batch conversion (ZIP / directory input)",
    )

    parser.add_argument("-b", "--bpp", type=int, help="bits per pixel")
    parser.add_argument(
        "-t",
        "--type",
        type=str_to_type,
        default=None,
        help="machine type ([0]:x68 1:88va 2:towns 3:mac 15:gp). "
        "default: chosen from bpp",
    )
    parser.add_argument("-m", "--mode", type=int, help="specify mode")
    parser.add_argument("-c", "--comment", type=str, help="comment")
    parser.add_argument(
        "--reform", type=str, metavar="ORDER", help="specify image reform directive"
    )
    parser.add_argument(
        "--dither",
        metavar="N",
        default=Dither.NONE,
        type=str_to_dither,
        help="Specify dither method (1:Bayer, 2:FloydSteinberg)",
    )
    parser.add_argument("--show", action="store_true")
    parser.add_argument(
        "--sheet",
        action="store_true",
        help="also make contact sheets in <out>/_contact (batch conversion)",
    )
    parser.add_argument(
        "--sheet-cols",
        type=int,
        default=8,
        metavar="N",
        help="contact sheet columns (default: 8)",
    )
    parser.add_argument(
        "--sheet-rows",
        type=int,
        default=8,
        metavar="N",
        help="contact sheet rows per sheet (default: 8)",
    )
    parser.add_argument(
        "--aspect",
        choices=["metadata", "resize"],
        help="reflect pixel aspect ratio in batch conversion: "
        "metadata=PNG pHYs only, resize=resample to square pixels",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Specifying this will force the existing file to be overwritten.",
    )
    return parser


def raise_for_exists(path: Path, force: bool):
    if not force and path.exists():
        raise FileExistsError(str(path))


def make_output_path(args: Namespace, suffix: str) -> Path:
    output = args.output or Path(args.input.name).with_suffix(suffix)
    raise_for_exists(output, args.force)
    return output


def load_input_image(args: Namespace) -> Image.Image:
    if str(args.input) == "-":
        grabbed = ImageGrab.grabclipboard()
        if grabbed is None or (isinstance(grabbed, list) and not grabbed):
            raise ValueError("Image not found in clipboard")
        if isinstance(grabbed, list):
            with Image.open(grabbed[0]) as im:
                image = im.copy()
        else:
            image = grabbed
        args.input = Path(f"clipboard_{int(time.time())}")
        return image
    with Image.open(args.input) as im:
        return im.copy()


def main_encode(args: Namespace):
    im = load_input_image(args)
    out = make_output_path(args, ".pic")

    if args.reform:
        im = reform(im, args.reform)

    buf = io.BytesIO()
    encode(
        buf,
        im,
        bpp=args.bpp,
        type=args.type,
        mode=args.mode,
        comment=args.comment,
        dither=args.dither,
    )

    with out.open("wb") as f:
        # 余分なbyte は pic.r のエラー対策
        f.write(buf.getvalue() + b"\x00\x00")

    if args.show:
        shown = decode(buf.getvalue())
        assert isinstance(shown, Image.Image)
        shown.show()


def main_decode(args: Namespace):
    with args.input.open("rb") as f:
        im = decode(f, partial=True)
    assert isinstance(im, Image.Image)
    if args.show:
        im.show()
        return
    out = make_output_path(args, ".png")
    im.save(str(out))


def reform_padding(img: Image.Image, match: re.Match) -> Image.Image:
    w, h, fill = match.groups()
    return padding_image(img, (int(w), int(h)), fill)


def reform_resize(img: Image.Image, match: re.Match) -> Image.Image:
    w, h = (int(v) for v in match.groups())
    if w < 1 or h < 1:
        raise ValueError("resize size must be >= 1")
    return img.resize((w, h))


def reform_limit(img: Image.Image, match: re.Match) -> Image.Image:
    return limit_image_size(img, int(match.groups()[0]))


def reform(img, order: str):
    rex = functools.partial(re.compile, flags=re.IGNORECASE)
    functions = [
        (rex(r"^L(\d+)$"), reform_limit),
        (rex(r"^(\d+)x(\d+)$"), reform_resize),
        (rex(r"^(\d+):(\d+)(#(?:[0-9a-f]{3}|[0-9a-f]{6}))?$"), reform_padding),
    ]
    for directive in order.split(","):
        for pattern, func in functions:
            match = pattern.match(directive)
            if match:
                img = func(img, match)
                break
        else:
            raise ValueError(f"'{directive}' is invalid directive")
    return img


def limit_image_size(
    img: Image.Image, maxlen: int = 512, minlen: int | None = None
) -> Image.Image:
    if maxlen is not None:
        if maxlen < 1:
            raise ValueError("max length must be >= 1")
        s = maxlen / max(img.size)
        if s < 1:
            size = tuple(max(1, int(x * s)) for x in img.size)
            img = img.resize(size, Image.Resampling.LANCZOS)

    if minlen is not None:
        if minlen < 1:
            raise ValueError("min length must be >= 1")
        s = minlen / min(img.size)
        if s > 1:
            size = tuple(max(1, int(x * s)) for x in img.size)
            img = img.resize(size)
    return img


def padding_image(img: Image.Image, aspect, fill_color=None) -> Image.Image:
    """縦横比が aspect になるよう余白を追加する（元画像は切り取らない）。"""
    aw, ah = aspect
    if aw < 1 or ah < 1:
        raise ValueError("aspect must be >= 1")
    width, height = img.size
    scale = max(width / aw, height / ah)
    new_width = max(width, math.ceil(aw * scale))
    new_height = max(height, math.ceil(ah * scale))
    if (new_width, new_height) == img.size:
        return img

    if img.mode == "P" and fill_color is not None:
        img = img.convert("RGB")
    fill = fill_color if fill_color is not None else 0
    new_img = Image.new(img.mode, (new_width, new_height), fill)
    left = (new_width - width) // 2
    top = (new_height - height) // 2
    new_img.paste(img, (left, top))
    return new_img


def main_batch(args: Namespace) -> int:
    if args.output is not None and args.out is not None:
        raise ValueError("specify output either positionally or with -o, not both")
    if (
        args.bpp is not None
        or args.type is not None
        or args.mode is not None
        or args.comment is not None
        or args.reform is not None
        or args.dither is not Dither.NONE
        or args.show
    ):
        raise ValueError("encode options cannot be used with batch conversion")
    out_dir = args.out or args.output or Path("png")
    _ok, ng, _skipped = convert_batch(
        args.input,
        out_dir,
        force=args.force,
        sheet=args.sheet,
        sheet_cols=args.sheet_cols,
        sheet_rows=args.sheet_rows,
        aspect=args.aspect,
    )
    return 1 if ng else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.input.is_dir() or args.input.suffix.lower() == ".zip":
            return main_batch(args)
        if args.out is not None or args.sheet or args.aspect is not None:
            raise ValueError(
                "-o/--sheet/--aspect are only for batch conversion "
                "(ZIP / directory input)"
            )
        if args.input.suffix.lower() != ".pic":
            main_encode(args)
        else:
            main_decode(args)
    except (PicError, ValueError, RuntimeError, OSError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
