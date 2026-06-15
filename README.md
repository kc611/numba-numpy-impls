# numba-numpy-impls

Small Numba-compatible implementations for NumPy features that are missing from
Numba's nopython mode.

## Included functions

This repository currently provides JIT-compatible replacements for a focused
subset of the unsupported APIs:

- `apply_along_axis` for 2-D arrays and scalar-return callbacks
- `compress` for 1-D arrays
- `gradient` for 1-D arrays
- `ix_` for two 1-D index arrays
- `meshgrid` for two 1-D inputs
- `packbits` / `unpackbits`
- `pad` for 1-D constant padding
- `poly` / `polyval`

## Installation

```bash
pip install -e .
```

## Tests

```bash
python -m unittest discover -v
```
