"""Python ctypes wrapper for libexl3_metal.dylib (bit-exact Apple Silicon Metal EXL3 quantize_tiles).

Works with zero third-party dependencies (standard library `array`), or with PyTorch/NumPy buffers
for dropping into `exllamav3`'s `quantize.py` on macOS.
"""

from __future__ import annotations

import array
import ctypes
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DYLIB = _ROOT / "build" / "libexl3_metal.dylib"
_DEFAULT_METAL = _ROOT / "metal" / "exl3_quant.metal"

_LIB: ctypes.CDLL | None = None


def init(dylib_path: str | Path = _DEFAULT_DYLIB, metal_path: str | Path = _DEFAULT_METAL) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(dylib_path))
    lib.exl3_metal_init.argtypes = [ctypes.c_char_p]
    lib.exl3_metal_init.restype = ctypes.c_int32
    lib.exl3_metal_quantize_tiles.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.exl3_metal_quantize_tiles.restype = ctypes.c_int32
    rc = lib.exl3_metal_init(str(metal_path).encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"exl3_metal_init failed with code {rc}")
    _LIB = lib
    return lib


def quantize_tiles_raw(
    tiles_f32: array.array,
    K: int = 4,
    cb: int = 1,
) -> tuple[array.array, array.array]:
    """Quantize a flat float32 array of shape [num_tiles * 256] on Apple Silicon Metal.

    Returns (reconstructed_f32_array, indices_u16_array).
    """
    if len(tiles_f32) % 256 != 0:
        raise ValueError("tiles_f32 length must be a multiple of 256")
    num_tiles = len(tiles_f32) // 256
    lib = init()
    out_f32 = array.array("f", [0.0]) * len(tiles_f32)
    out_u16 = array.array("H", [0]) * len(tiles_f32)

    in_ptr = (ctypes.c_float * len(tiles_f32)).from_buffer(tiles_f32)
    out_ptr = (ctypes.c_float * len(out_f32)).from_buffer(out_f32)
    idx_ptr = (ctypes.c_uint16 * len(out_u16)).from_buffer(out_u16)

    rc = lib.exl3_metal_quantize_tiles(in_ptr, out_ptr, idx_ptr, num_tiles, K, cb)
    if rc != 0:
        raise RuntimeError(f"exl3_metal_quantize_tiles failed with code {rc}")
    return out_f32, out_u16


if __name__ == "__main__":
    import math
    import time

    # Smoke test: 256 synthetic Gaussian-like tiles at K=4, cb=1 (mcg)
    n_tiles = 256
    data = array.array("f", [math.sin(i * 0.137) * 0.8 for i in range(n_tiles * 256)])
    init()
    t0 = time.perf_counter()
    q_vals, q_idx = quantize_tiles_raw(data, K=4, cb=1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    mse = sum((a - b) ** 2 for a, b in zip(data, q_vals)) / len(data)
    ref = sum(a * a for a in data) / len(data)
    nmse = mse / max(ref, 1e-18)
    print(f"Python ctypes Metal bridge PASS | {n_tiles} tiles in {dt_ms:.1f} ms | NMSE={nmse:.6f} | idx[0]={q_idx[0]}")
