import numpy as np
from numba import njit


@njit(cache=True)
def _pair(value):
    if isinstance(value, tuple):
        return value[0], value[1]
    return value, value


@njit(cache=True)
def apply_along_axis(func1d, axis, arr):
    if arr.ndim != 2:
        raise ValueError("apply_along_axis only supports 2-D arrays")
    if axis == 0:
        out = np.empty(arr.shape[1], dtype=np.float64)
        for j in range(arr.shape[1]):
            out[j] = func1d(arr[:, j])
        return out
    if axis == 1:
        out = np.empty(arr.shape[0], dtype=np.float64)
        for i in range(arr.shape[0]):
            out[i] = func1d(arr[i, :])
        return out
    raise ValueError("axis must be 0 or 1")


@njit(cache=True)
def compress(condition, a):
    n = min(condition.size, a.size)
    count = 0
    for i in range(n):
        if condition[i]:
            count += 1
    out = np.empty(count, dtype=a.dtype)
    j = 0
    for i in range(n):
        if condition[i]:
            out[j] = a[i]
            j += 1
    return out


@njit(cache=True)
def gradient(a):
    out = np.empty(a.size, dtype=np.float64)
    if a.size == 0:
        return out
    if a.size == 1:
        out[0] = 0.0
        return out
    out[0] = a[1] - a[0]
    for i in range(1, a.size - 1):
        out[i] = (a[i + 1] - a[i - 1]) / 2.0
    out[a.size - 1] = a[a.size - 1] - a[a.size - 2]
    return out


@njit(cache=True)
def ix_(a, b):
    out_a = np.empty((a.size, 1), dtype=a.dtype)
    out_b = np.empty((1, b.size), dtype=b.dtype)
    for i in range(a.size):
        out_a[i, 0] = a[i]
    for j in range(b.size):
        out_b[0, j] = b[j]
    return out_a, out_b


@njit(cache=True)
def meshgrid(x, y):
    xx = np.empty((y.size, x.size), dtype=x.dtype)
    yy = np.empty((y.size, x.size), dtype=y.dtype)
    for i in range(y.size):
        for j in range(x.size):
            xx[i, j] = x[j]
            yy[i, j] = y[i]
    return xx, yy


@njit(cache=True)
def packbits(a):
    out = np.zeros((a.size + 7) // 8, dtype=np.uint8)
    for i in range(a.size):
        if a[i] != 0:
            out[i // 8] |= np.uint8(1 << (7 - (i % 8)))
    return out


@njit(cache=True)
def pad(a, pad_width, constant_values=0):
    before, after = _pair(pad_width)
    left, right = _pair(constant_values)
    out = np.empty(a.size + before + after, dtype=a.dtype)
    for i in range(before):
        out[i] = left
    for i in range(a.size):
        out[before + i] = a[i]
    for i in range(after):
        out[before + a.size + i] = right
    return out


@njit(cache=True)
def poly(roots):
    coeffs = np.zeros(roots.size + 1, dtype=roots.dtype)
    coeffs[0] = 1
    width = 1
    for r in roots:
        next_coeffs = np.zeros(roots.size + 1, dtype=roots.dtype)
        for i in range(width):
            next_coeffs[i] += coeffs[i]
            next_coeffs[i + 1] -= coeffs[i] * r
        coeffs = next_coeffs
        width += 1
    return coeffs


@njit(cache=True)
def polyval(coeffs, x):
    out = np.zeros_like(x, dtype=np.float64)
    for c in coeffs:
        out = out * x + c
    return out


@njit(cache=True)
def unpackbits(a):
    out = np.zeros(a.size * 8, dtype=np.uint8)
    for i in range(a.size):
        value = a[i]
        for j in range(8):
            out[i * 8 + j] = (value >> np.uint8(7 - j)) & np.uint8(1)
    return out
