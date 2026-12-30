"""x68pic-lightning: 稲妻が走る簡易PICビューア。

GLFW + OpenGL でフルスクリーン表示する。依存は任意依存
``x68pic[lightning]`` (glfw / PyOpenGL) で、デコーダ・エンコーダ本体には
含まれない。

キー操作:
    Esc / Q     終了
    Space / →   展開中は展開だけスキップして完成画像を表示、表示後は次の画像へ
    P           一時停止 / 再開
    A           アスペクト補正の切り替え（実機表示比率 ⇔ 正方形ピクセル）
    F           フルスクリーン / ウィンドウ切り替え
    L           補間（ニアレスト ⇔ リニア）切り替え
    M           マーク（パスを標準出力へ。--pause 中に有効）
"""

import ctypes
import random
import sys
import time
from argparse import ArgumentParser, ArgumentTypeError
from collections.abc import Iterable
from pathlib import Path

import numpy as np

try:
    import glfw
    from OpenGL import GL
except ImportError:  # 任意依存が入っていない
    glfw = None  # type: ignore[assignment]
    GL = None  # type: ignore[assignment]

import x68pic
from x68pic import ut
from x68pic.impl import _FORMATS
from x68pic.tools import decode_color


class Escape(Exception):
    pass


WINNAME = "x68pic-lightning"


def compute_viewport(fb_w: int, fb_h: int, aspect: float) -> tuple[int, int, int, int]:
    """アスペクト比を保って最大化し中央配置するビューポート (x, y, w, h)。"""
    if fb_w <= 0 or fb_h <= 0 or aspect <= 0:
        return 0, 0, max(fb_w, 0), max(fb_h, 0)
    if fb_w / fb_h > aspect:
        vp_h = fb_h
        vp_w = max(1, round(vp_h * aspect))
        return (fb_w - vp_w) // 2, 0, vp_w, vp_h
    vp_w = fb_w
    vp_h = max(1, round(vp_w / aspect))
    return 0, (fb_h - vp_h) // 2, vp_w, vp_h


_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
out vec2 vUv;
void main() {
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

_FRAGMENT_SHADER = """
#version 330 core
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
void main() {
    fragColor = texture(uTex, vUv);
}
"""


class Viewer:
    """GLFWウィンドウとテクスチャ表示を管理する。"""

    def __init__(
        self,
        *,
        fullscreen: bool = True,
        monitor_index: int = 0,
        corrected: bool = True,
        linear: bool = False,
    ):
        if glfw is None:
            raise RuntimeError(
                "glfw / PyOpenGL が必要です: pip install 'x68pic[lightning]'"
            )
        self.fullscreen = fullscreen
        self.corrected = corrected
        self.linear = linear
        self.paused = False
        self.marked = False
        self.decoding = False
        self.skip_decode = False
        self._skip = False
        self._aspect_dirty = False
        self._image_size = (0, 0)
        self._header = None
        self._tex_size = (0, 0)

        if not glfw.init():
            raise RuntimeError("GLFWの初期化に失敗しました")
        try:
            monitors = glfw.get_monitors()
            if not monitors:
                raise RuntimeError("モニタが見つかりません")
            self.monitor = monitors[min(monitor_index, len(monitors) - 1)]
            mode = glfw.get_video_mode(self.monitor)
            self._monitor_size = (mode.size.width, mode.size.height)
            self._monitor_pos = glfw.get_monitor_pos(self.monitor)

            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
            if fullscreen:
                glfw.window_hint(glfw.DECORATED, glfw.FALSE)
                glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
                width, height = self._monitor_size
            else:
                width, height = 960, 720
            self.window = glfw.create_window(width, height, WINNAME, None, None)
            if not self.window:
                raise RuntimeError("ウィンドウの作成に失敗しました")
            if fullscreen:
                glfw.set_window_pos(self.window, *self._monitor_pos)
            glfw.make_context_current(self.window)
            glfw.swap_interval(1)
            glfw.set_key_callback(self.window, self._on_key)
            glfw.set_mouse_button_callback(self.window, self._on_mouse)
            if fullscreen:
                glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_HIDDEN)
            self._init_gl()
        except Exception:
            glfw.terminate()
            raise

    def _init_gl(self):
        def compile_shader(source, kind):
            shader = GL.glCreateShader(kind)
            GL.glShaderSource(shader, source)
            GL.glCompileShader(shader)
            if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
                raise RuntimeError(GL.glGetShaderInfoLog(shader).decode())
            return shader

        vs = compile_shader(_VERTEX_SHADER, GL.GL_VERTEX_SHADER)
        fs = compile_shader(_FRAGMENT_SHADER, GL.GL_FRAGMENT_SHADER)
        self.program = GL.glCreateProgram()
        GL.glAttachShader(self.program, vs)
        GL.glAttachShader(self.program, fs)
        GL.glLinkProgram(self.program)
        GL.glDeleteShader(vs)
        GL.glDeleteShader(fs)
        if not GL.glGetProgramiv(self.program, GL.GL_LINK_STATUS):
            raise RuntimeError(GL.glGetProgramInfoLog(self.program).decode())

        # 位置 (x, y) と UV。画像は上から下なので V を反転する
        vertices = np.array(
            [
                -1,
                -1,
                0,
                1,
                1,
                -1,
                1,
                1,
                1,
                1,
                1,
                0,
                -1,
                -1,
                0,
                1,
                1,
                1,
                1,
                0,
                -1,
                1,
                0,
                0,
            ],
            dtype=np.float32,
        )
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(
            GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_STATIC_DRAW
        )
        stride = 4 * vertices.itemsize
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, None)
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(
            1,
            2,
            GL.GL_FLOAT,
            GL.GL_FALSE,
            stride,
            ctypes.c_void_p(2 * vertices.itemsize),
        )
        self.texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        self._apply_filter()
        GL.glClearColor(0, 0, 0, 1)

    def _apply_filter(self):
        filt = GL.GL_LINEAR if self.linear else GL.GL_NEAREST
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, filt)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filt)

    def close(self):
        if getattr(self, "window", None):
            glfw.destroy_window(self.window)
            self.window = None
        glfw.terminate()

    # -- 入力 ------------------------------------------------------------
    def _on_key(self, _window, key, _scancode, action, _mods):
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(self.window, True)
        elif key in (glfw.KEY_SPACE, glfw.KEY_ENTER, glfw.KEY_RIGHT):
            self._press_next()
        elif key == glfw.KEY_P:
            self.paused = not self.paused
        elif key == glfw.KEY_A:
            self.corrected = not self.corrected
            self._aspect_dirty = True
            print(
                "アスペクト補正: "
                + ("実機表示比率" if self.corrected else "正方形ピクセル"),
                file=sys.stderr,
            )
        elif key == glfw.KEY_F:
            self._toggle_fullscreen()
        elif key == glfw.KEY_L:
            self.linear = not self.linear
            self._apply_filter()
            self._aspect_dirty = True
        elif key == glfw.KEY_M:
            self.marked = True

    def _on_mouse(self, _window, button, action, _mods):
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            self._press_next()

    def _press_next(self):
        # 展開中は展開表示だけをスキップして完成画像へ進む。
        # 表示後（--pause中など）は次の画像へ進む。
        if self.decoding:
            self.skip_decode = True
            self.paused = False
        else:
            self._skip = True

    def _toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            glfw.set_window_attrib(self.window, glfw.DECORATED, glfw.FALSE)
            glfw.set_window_size(self.window, *self._monitor_size)
            glfw.set_window_pos(self.window, *self._monitor_pos)
            glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_HIDDEN)
        else:
            glfw.set_window_attrib(self.window, glfw.DECORATED, glfw.TRUE)
            glfw.set_window_size(self.window, 960, 720)
            glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_NORMAL)
        self._aspect_dirty = True

    def _check_events(self):
        glfw.poll_events()
        if glfw.window_should_close(self.window):
            raise Escape

    # -- 表示 ------------------------------------------------------------
    def set_image_info(self, header):
        self._header = header
        self.marked = False
        self.paused = False
        self._skip = False

    def show(self, rgb: np.ndarray):
        """RGB配列 (H, W, 3) をアスペクト補正して最大サイズで表示する。"""
        height, width = rgb.shape[:2]
        self._image_size = (width, height)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        if self._tex_size != (width, height):
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_RGB8,
                width,
                height,
                0,
                GL.GL_RGB,
                GL.GL_UNSIGNED_BYTE,
                np.ascontiguousarray(rgb),
            )
            self._tex_size = (width, height)
        else:
            GL.glTexSubImage2D(
                GL.GL_TEXTURE_2D,
                0,
                0,
                0,
                width,
                height,
                GL.GL_RGB,
                GL.GL_UNSIGNED_BYTE,
                np.ascontiguousarray(rgb),
            )
        self._draw()
        self._check_events()
        while self.paused:
            glfw.wait_events_timeout(0.1)
            if glfw.window_should_close(self.window):
                raise Escape
            if self._aspect_dirty:
                self._draw()

    def _draw(self):
        fb_w, fb_h = glfw.get_framebuffer_size(self.window)
        width, height = self._image_size
        if self.corrected and self._header is not None:
            # 拡張ヘッダ等を踏まえた実機表示比率 (x68pic.ut)
            aspect = float(ut.display_aspect(self._header))
        else:
            aspect = width / height if height else 1.0
        GL.glViewport(*compute_viewport(fb_w, fb_h, aspect))
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        GL.glUseProgram(self.program)
        GL.glBindVertexArray(self.vao)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        glfw.swap_buffers(self.window)
        self._aspect_dirty = False

    def wait_pause(self, duration: float | str | None) -> bool:
        """表示後の待ち。マークされたら True。"""
        if duration == "unset":
            return self.marked
        expiry = None if duration is None else time.time() + duration
        while expiry is None or time.time() < expiry:
            glfw.wait_events_timeout(0.05)
            if glfw.window_should_close(self.window):
                raise Escape
            if self._aspect_dirty:
                self._draw()
            if self._skip:
                self._skip = False
                break
        return self.marked


class decode_with_show:
    """デコードの途中経過を逐次表示しながらPICを読む。"""

    def __init__(self, viewer: Viewer, step: float):
        self.viewer = viewer
        self.step = step
        self.aux: dict = {}
        self._clut: np.ndarray | None = None
        self._clut_ready = False
        self._next_show = 0
        self._header_seen = False

    def __call__(self, buf):
        self.aux = {}
        self._clut = None
        self._clut_ready = False
        self._next_show = 0
        self._header_seen = False
        self.viewer.decoding = True
        self.viewer.skip_decode = False
        try:
            image = x68pic.decode(
                buf,
                aux_out=self.aux,
                progress=self._on_progress,
                progress_step=1,
                partial=True,
            )
        finally:
            self.viewer.decoding = False
        # 最終フレームは完成画像をそのまま出す（mode2や24bitも正しく表示される）
        self.viewer.show(np.asarray(image.convert("RGB")))
        return image

    def _on_progress(self, pixel: np.ndarray, done: int):
        if not self._header_seen and "header" in self.aux:
            self.viewer.set_image_info(self.aux["header"])
            self._header_seen = True
        if self.viewer.skip_decode:
            return
        if done >= pixel.size:
            return
        drawstep = max(1, int(pixel.shape[1] * self.step))
        if self._next_show == 0:
            self._next_show = drawstep
        if done < self._next_show:
            return
        self._next_show = done + drawstep
        self.viewer.show(self._to_rgb(pixel))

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
        return decode_color(pal, format, order="rgb")[0]

    def _to_rgb(self, pix: np.ndarray) -> np.ndarray:
        if not self._clut_ready:
            self._clut = self._make_clut()
            self._clut_ready = True
        if self._clut is None:
            # 24bit: g8r8b8 コードをバイト列として見る
            b, r, g, _a = np.moveaxis(
                pix.view(dtype=np.uint8).reshape(pix.shape + (4,)), -1, 0
            )
            return np.dstack([r, g, b])
        return self._clut[pix]


def collect_pic_paths(paths: Iterable[Path]) -> list[Path]:
    """ファイルとディレクトリから .pic（大文字含む）を集めてソートする。"""
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(
                p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".pic"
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


def parse_args(argv: list[str] | None = None):
    """--pause は秒数を省略できるため、次が数値でなければパスとみなす。

    そのままだと ``--pause d:/emu/x68`` のパスを秒数として読んでしまうので、
    秒数なしの --pause は引数列の末尾へ移してから argparse に渡す。
    """
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    i = 0
    while i < len(argv):
        if (
            argv[i] == "--pause"
            and i + 1 < len(argv)
            and not argv[i + 1].startswith("-")
        ):
            try:
                float(argv[i + 1])
            except ValueError:
                # 次は秒数ではないので、--pause は秒数なし指定
                argv.append(argv.pop(i))
                continue
        i += 1
    return build_parser().parse_args(argv)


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
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="start in a window instead of fullscreen (F toggles)",
    )
    parser.add_argument(
        "--monitor", type=int, default=0, metavar="N", help="monitor index"
    )
    parser.add_argument(
        "--square",
        action="store_true",
        help="start with square pixels instead of aspect correction (A toggles)",
    )
    parser.add_argument(
        "--shuffle",
        "--suffle",
        action="store_true",
        help="show images in random order",
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="linear filtering instead of nearest neighbor (L toggles)",
    )
    return parser


def main(argv: list[str] | None = None):
    parser = build_parser()
    args = parse_args(argv)
    if glfw is None:
        print(
            "glfw / PyOpenGL が必要です: pip install 'x68pic[lightning]'",
            file=sys.stderr,
        )
        return 1
    if not args.path:
        parser.error("path is required")

    viewer = Viewer(
        fullscreen=not args.windowed,
        monitor_index=args.monitor,
        corrected=not args.square,
        linear=args.linear,
    )

    def view(path: Path):
        decode = decode_with_show(viewer, args.step)
        try:
            with path.open("rb") as f:
                image = decode(f)
            if image is not None and viewer.wait_pause(args.pause):
                # Windows環境でもLFに統一する (CRが邪魔になる)
                # x68pic-lightning d:/emu/x68 --pause | xargs cp -pv --target-directory=.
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

    pics = collect_pic_paths(args.path)
    if args.shuffle:
        random.shuffle(pics)
    try:
        for pic in pics:
            view(pic)
    except Escape:
        return 0
    finally:
        viewer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
