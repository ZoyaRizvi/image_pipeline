import ctypes
import os
import numpy as np
from pathlib import Path
from PIL import Image

_LIB_PATH = Path(__file__).parent.parent / "neon" / "libneon_filters.dylib"

_lib = None

def _load_lib():
    global _lib
    if _lib is not None:
        return _lib

    if not _LIB_PATH.exists():
        raise FileNotFoundError(
            f"NEON library not found at {_LIB_PATH}\n"
            f"Build it first:\n"
            f"  cd image_pipeline/neon\n"
            f"  make"
        )

    _lib = ctypes.CDLL(str(_LIB_PATH))

    _u8_p = ctypes.POINTER(ctypes.c_uint8)

    for fn_name in ("gaussian_blur_bridge",
                    "sobel_edges_bridge",
                    "histogram_equalize_bridge"):
        fn = getattr(_lib, fn_name)
        fn.argtypes = [
            _u8_p,
            _u8_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        fn.restype = None

    _lib.neon_available.argtypes = []
    _lib.neon_available.restype  = ctypes.c_int

    return _lib


def _to_u8_ptr(arr: np.ndarray):
    assert arr.dtype == np.uint8, f"Expected uint8, got {arr.dtype}"
    assert arr.flags["C_CONTIGUOUS"], "Array must be C-contiguous"
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _prepare_image(arr: np.ndarray) -> np.ndarray:
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr


def neon_available() -> bool:
    lib = _load_lib()
    return bool(lib.neon_available())


def gaussian_blur(img: np.ndarray) -> np.ndarray:
    lib = _load_lib()
    img = _prepare_image(img)
    h, w = img.shape
    dst = np.empty_like(img)
    lib.gaussian_blur_bridge(
        _to_u8_ptr(img), 
        _to_u8_ptr(dst),
        ctypes.c_int(w), 
        ctypes.c_int(h))
    return dst


def sobel_edges(img: np.ndarray) -> np.ndarray:
    lib = _load_lib()
    img = _prepare_image(img)
    h, w = img.shape
    dst = np.empty_like(img)
    lib.sobel_edges_bridge(
        _to_u8_ptr(img), 
        _to_u8_ptr(dst),
        ctypes.c_int(w), 
        ctypes.c_int(h))
    return dst


def histogram_equalize(img: np.ndarray) -> np.ndarray:
    lib = _load_lib()
    img = _prepare_image(img)
    h, w = img.shape
    dst = np.empty_like(img)
    lib.histogram_equalize_bridge(
        _to_u8_ptr(img), 
        _to_u8_ptr(dst),
        ctypes.c_int(w), 
        ctypes.c_int(h))
    return dst


def load_image(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


def save_image(arr: np.ndarray, path: str) -> None:
    Image.fromarray(arr, mode="L").save(path)


def process_image(path: str) -> dict:
    img = load_image(path)
    return {
        "blur":      gaussian_blur(img),
        "edges":     sobel_edges(img),
        "equalized": histogram_equalize(img),
    }
