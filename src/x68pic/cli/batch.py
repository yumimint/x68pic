"""PICの一括変換: ZIP / ディレクトリ内の .pic をまとめてPNG化する。"""

import io
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path

import x68pic


def _safe_relative_path(name: str) -> Path:
    """ZIP内のパスを、出力先の外へ出ない相対パスにする。"""
    parts = []
    for part in name.replace("\\", "/").split("/"):
        if part in ("", ".", ".."):
            continue
        if len(part) == 2 and part[1] == ":":  # ドライブレター
            continue
        parts.append(part)
    return Path(*parts) if parts else Path("unnamed.pic")


def iter_inputs(src: Path) -> Iterator[tuple[str, Path, bytes]]:
    """(表示名, 相対パス, バイト列) を順に返す。"""
    if src.is_dir():
        for path in sorted(src.rglob("*")):
            if path.is_file() and path.suffix.lower() == ".pic":
                yield str(path), path.relative_to(src), path.read_bytes()
    elif src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as archive:
            for info in archive.infolist():
                if not info.is_dir() and info.filename.lower().endswith(".pic"):
                    yield (
                        info.filename,
                        _safe_relative_path(info.filename),
                        archive.read(info),
                    )
    else:
        yield str(src), Path(src.name), src.read_bytes()


def _assign_output(rel: Path, used: set[str]) -> Path:
    """大文字小文字を区別しない環境でも衝突しない出力パスを割り当てる。"""
    out = rel.with_suffix(".png")
    base, n = out, 2
    while str(out).lower() in used:
        out = base.with_name(f"{base.stem}_{n}{base.suffix}")
        n += 1
    used.add(str(out).lower())
    return out


def convert_batch(
    src: Path, out_dir: Path, *, force: bool = False
) -> tuple[int, int, int]:
    """src 内のPICを out_dir へPNGとして書き出す。

    壊れたPICは名前を出して飛ばす。戻り値は (成功, 失敗, スキップ) 件数。
    """
    ok = ng = skipped = 0
    used: set[str] = set()
    for name, rel, data in iter_inputs(src):
        out = out_dir / _assign_output(rel, used)
        if out.exists() and not force:
            print(f"skip (既存): {name}")
            skipped += 1
            continue
        try:
            image = x68pic.decode(io.BytesIO(data))
        except Exception as e:  # noqa: BLE001 - 壊れたPICで全体を止めない
            print(f"NG: {name}: {e}", file=sys.stderr)
            ng += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        image.save(out)
        ok += 1

    print(f"完了: {ok}件変換, {ng}件失敗, {skipped}件スキップ -> {out_dir}")
    return ok, ng, skipped
