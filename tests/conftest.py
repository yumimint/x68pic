"""テスト共通のヘルパーとフィクスチャ。"""

import io

import numpy as np
import pytest
from PIL import Image

import x68pic


def encode_to_bytes(im, **kwargs) -> bytes:
    buf = io.BytesIO()
    x68pic.encode(buf, im, **kwargs)
    return buf.getvalue()


@pytest.fixture
def sample_image() -> Image.Image:
    """グラデーションと色ブロックを含む決定的なテスト画像 (53x37)。"""
    width, height = 53, 37
    y, x = np.mgrid[0:height, 0:width]
    arr = np.dstack(
        [
            (x * 255 // (width - 1)).astype(np.uint8),
            (y * 255 // (height - 1)).astype(np.uint8),
            ((x + y) * 255 // (width + height - 2)).astype(np.uint8),
        ]
    )
    # 連鎖（縦方向の同色）や色キャッシュを踏むためのブロック
    arr[5:15, 5:20] = (255, 0, 0)
    arr[20:30, 30:45] = (0, 128, 255)
    arr[::7, ::5] = (255, 255, 0)
    return Image.fromarray(arr)


@pytest.fixture
def gradient_image() -> Image.Image:
    """ディザの効果が見える滑らかなグラデーション (64x64)。"""
    y, x = np.mgrid[0:64, 0:64]
    arr = np.dstack(
        [
            (x * 4).astype(np.uint8),
            (y * 4).astype(np.uint8),
            np.full((64, 64), 128, dtype=np.uint8),
        ]
    )
    return Image.fromarray(arr)
