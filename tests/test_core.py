import unittest

import numpy as np
from numba import njit

from numba_numpy_impls import (
    apply_along_axis,
    compress,
    gradient,
    ix_,
    meshgrid,
    packbits,
    pad,
    poly,
    polyval,
    unpackbits,
)


@njit(cache=True)
def _square_sum(x):
    total = 0.0
    for i in range(x.size):
        total += x[i] * x[i]
    return total


class CoreTests(unittest.TestCase):
    def test_apply_along_axis(self):
        arr = np.arange(6.0).reshape(2, 3)
        np.testing.assert_allclose(
            apply_along_axis(_square_sum, 0, arr),
            np.array([9.0, 17.0, 29.0]),
        )
        np.testing.assert_allclose(
            apply_along_axis(_square_sum, 1, arr),
            np.array([5.0, 50.0]),
        )

    def test_compress(self):
        result = compress(np.array([True, False, True]), np.array([1, 2, 3]))
        np.testing.assert_array_equal(result, np.array([1, 3]))

    def test_gradient(self):
        arr = np.array([1.0, 2.0, 4.0, 7.0])
        np.testing.assert_allclose(gradient(arr), np.gradient(arr))

    def test_ix_(self):
        left, right = ix_(np.array([1, 2]), np.array([3, 4, 5]))
        exp_left, exp_right = np.ix_(np.array([1, 2]), np.array([3, 4, 5]))
        np.testing.assert_array_equal(left, exp_left)
        np.testing.assert_array_equal(right, exp_right)

    def test_meshgrid(self):
        xx, yy = meshgrid(np.array([1, 2, 3]), np.array([4, 5]))
        exp_xx, exp_yy = np.meshgrid(np.array([1, 2, 3]), np.array([4, 5]))
        np.testing.assert_array_equal(xx, exp_xx)
        np.testing.assert_array_equal(yy, exp_yy)

    def test_packbits_round_trip(self):
        values = np.array([1, 0, 1, 1, 0, 0, 0, 1, 1], dtype=np.uint8)
        packed = packbits(values)
        np.testing.assert_array_equal(packed, np.packbits(values))
        unpacked = unpackbits(packed)
        np.testing.assert_array_equal(unpacked[: values.size], values)

    def test_pad(self):
        arr = np.array([1, 2, 3])
        np.testing.assert_array_equal(pad(arr, 2), np.pad(arr, 2))
        np.testing.assert_array_equal(
            pad(arr, (1, 2), (9, 8)),
            np.pad(arr, (1, 2), constant_values=(9, 8)),
        )

    def test_poly(self):
        roots = np.array([1.0, 2.0])
        np.testing.assert_allclose(poly(roots), np.poly(roots))

    def test_polyval(self):
        coeffs = np.array([2.0, 3.0])
        x = np.array([1.0, 2.0, 5.0])
        np.testing.assert_allclose(polyval(coeffs, x), np.polyval(coeffs, x))


if __name__ == "__main__":
    unittest.main()
