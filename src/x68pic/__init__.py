from x68pic.impl import (
    MachineType,
    PicError,
    PicFormatError,
    decode,
    encode,
    header,
    new_header,
    split_pic,
)
from x68pic.tools import Dither
from x68pic.ut import exlz_decompress

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _metadata_version

    __version__ = _metadata_version("x68pic")
except PackageNotFoundError:  # 未インストール状態（ソースツリーから直接実行など）
    __version__ = "unknown"

__all__ = [
    "Dither",
    "MachineType",
    "PicError",
    "PicFormatError",
    "decode",
    "encode",
    "exlz_decompress",
    "header",
    "new_header",
    "split_pic",
]
