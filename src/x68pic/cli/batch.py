"""PICの一括変換: ZIP / ディレクトリ内の .pic をまとめてPNG化する。"""

import io
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import x68pic
from x68pic import ut

# コンタクトシートのサムネイル枠とラベル高さ
THUMB_SIZE = (192, 144)
LABEL_HEIGHT = 18
SHEET_PADDING = 4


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


def _thumbnail(
    image: Image.Image, display_aspect: float | None = None
) -> Image.Image:
    thumb = image.convert("RGB")
    if display_aspect is None:
        thumb.thumbnail(THUMB_SIZE, Image.Resampling.LANCZOS)
        return thumb
    # 表示アスペクト比で枠に収まるサイズへ
    box_w, box_h = THUMB_SIZE
    if box_w / box_h > display_aspect:
        size = (max(1, round(box_h * display_aspect)), box_h)
    else:
        size = (box_w, max(1, round(box_w / display_aspect)))
    return thumb.resize(size, Image.Resampling.LANCZOS)


def _render_sheet(
    entries: list[tuple[str, Image.Image | None]], cols: int
) -> Image.Image:
    rows = (len(entries) + cols - 1) // cols
    cell_w = THUMB_SIZE[0] + SHEET_PADDING
    cell_h = THUMB_SIZE[1] + LABEL_HEIGHT + SHEET_PADDING
    sheet = Image.new(
        "RGB",
        (cols * cell_w + SHEET_PADDING, rows * cell_h + SHEET_PADDING),
        (32, 32, 32),
    )
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:  # 古いPillow
        font = ImageFont.load_default()
    for index, (label, thumb) in enumerate(entries):
        x = SHEET_PADDING + (index % cols) * cell_w
        y = SHEET_PADDING + (index // cols) * cell_h
        if thumb is None:
            draw.rectangle(
                [x, y, x + THUMB_SIZE[0] - 1, y + THUMB_SIZE[1] - 1],
                fill=(80, 24, 24),
            )
            draw.text((x + 6, y + 6), "NG", fill=(255, 160, 160), font=font)
        else:
            sheet.paste(
                thumb,
                (
                    x + (THUMB_SIZE[0] - thumb.width) // 2,
                    y + (THUMB_SIZE[1] - thumb.height) // 2,
                ),
            )
        # ラベルはファイル名だけ。長いものは切り詰める
        text = Path(label).name
        while text and draw.textlength(text, font=font) > THUMB_SIZE[0]:
            text = text[:-2]
        draw.text((x, y + THUMB_SIZE[1] + 2), text, fill=(220, 220, 220), font=font)
    return sheet


def convert_batch(
    src: Path,
    out_dir: Path,
    *,
    force: bool = False,
    sheet: bool = False,
    sheet_cols: int = 8,
    sheet_rows: int = 8,
    aspect: str | None = None,
) -> tuple[int, int, int]:
    """src 内のPICを out_dir へPNGとして書き出す。

    壊れたPICは名前を出して飛ばす。戻り値は (成功, 失敗, スキップ) 件数。
    sheet=True なら out_dir/_contact/ にコンタクトシートも作る。

    aspect はアスペクト比（ドット比）の反映方法。判定は x68pic.ut による。
    - None: 反映しない（ピクセルそのまま）
    - "metadata": ピクセルはそのままで、PNGのpHYs（dpi比）にドット比を書く
    - "resize": 正方ドットになるよう横幅をリサイズする（ニアレスト）
    コンタクトシートのサムネイルは aspect 指定時に表示比率で描く。
    """
    if sheet_cols < 1 or sheet_rows < 1:
        raise ValueError("sheet cols/rows must be >= 1")
    if aspect not in (None, "metadata", "resize"):
        raise ValueError(f"aspect must be None, 'metadata' or 'resize', {aspect!r}")
    ok = ng = skipped = 0
    used: set[str] = set()
    entries: list[tuple[str, Image.Image | None]] = []
    sheet_index = 0
    sheets_written = sheets_skipped = 0

    def flush_sheet():
        nonlocal sheet_index, sheets_written, sheets_skipped
        if not entries:
            return
        sheet_index += 1
        path = out_dir / "_contact" / f"contact-{sheet_index:03d}.png"
        if path.exists() and not force:
            sheets_skipped += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            _render_sheet(entries, sheet_cols).save(path)
            sheets_written += 1
        entries.clear()

    for name, rel, data in iter_inputs(src):
        out = out_dir / _assign_output(rel, used)
        exists = out.exists() and not force
        if exists and not sheet:
            print(f"skip (既存): {name}")
            skipped += 1
            continue
        aux: dict = {}
        try:
            image = x68pic.decode(io.BytesIO(data), aux_out=aux, partial=True)
        except Exception as e:  # noqa: BLE001 - 壊れたPICで全体を止めない
            print(f"NG: {name}: {e}", file=sys.stderr)
            ng += 1
            if sheet:
                entries.append((name, None))
            continue
        if aux.get("truncated"):
            print(f"救済: {name}: 途中で切れているため読めたところまで変換")
        pixel_aspect = ut.pixel_aspect(aux["header"])
        if exists:
            print(f"skip (既存): {name}")
            skipped += 1
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            if aspect == "resize" and pixel_aspect != 1:
                width = max(1, round(image.width * float(pixel_aspect)))
                image.resize(
                    (width, image.height), Image.Resampling.NEAREST
                ).save(out)
            elif aspect == "metadata" and pixel_aspect != 1:
                # pHYs: dpi_y / dpi_x = ドット比（横/縦）になるよう書く
                image.save(out, dpi=(72, 72 * float(pixel_aspect)))
            else:
                image.save(out)
            ok += 1
        if sheet:
            display = (
                float(ut.display_aspect(aux["header"]))
                if aspect is not None
                else None
            )
            entries.append((name, _thumbnail(image, display)))
            if len(entries) >= sheet_cols * sheet_rows:
                flush_sheet()

    if sheet:
        flush_sheet()
        print(
            f"コンタクトシート: {sheets_written}枚作成, "
            f"{sheets_skipped}枚スキップ -> {out_dir / '_contact'}"
        )
    print(f"完了: {ok}件変換, {ng}件失敗, {skipped}件スキップ -> {out_dir}")
    return ok, ng, skipped
