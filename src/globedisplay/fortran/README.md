# Fast Fortran Reader for SPECFEM Binary Files

This directory contains a Fortran module that provides fast reading of SPECFEM unformatted binary files using stream access to manually handle Fortran record markers.

## How It Works

Fortran unformatted files have a specific structure:
```
[4-byte marker] [data] [4-byte marker]
```

The reader uses stream access to:
1. Read the leading 4-byte marker (record size in bytes)
2. Read the actual float data
3. Read the trailing marker and verify integrity

This approach is **32x faster** than pure Python/scipy implementation.

## Compilation

### Prerequisites
- `gfortran` or another Fortran compiler
- `numpy` with f2py (included with numpy)
- `meson` and `ninja` (for Python 3.12+)

### Quick Start

```bash
cd src/globedisplay/fortran
make
```

Or manually:
```bash
f2py -c reader.f90 -m fortran_reader
```

This creates `fortran_reader*.so` (platform-specific extension).

## Usage

### Recommended: High-level wrapper (automatic fallback)

```python
from globedisplay.load_snapshot_fast import load_coordinates, load_snapshot

# Automatically uses Fortran if compiled, falls back to Python otherwise
coords = load_coordinates('specfem3d_globe/OUTPUT_FILES/')
snapshot = load_snapshot('specfem3d_globe/OUTPUT_FILES/', 500)
```

### Advanced: Direct Fortran access

```python
from globedisplay.fortran import fortran_reader
import os

filename = 'bin_movie_000500.d'
file_size = os.path.getsize(filename)
max_floats = file_size // 4 * 2  # Generous buffer

data, ndata = fortran_reader.read_fortran_unformatted(filename, max_floats)
snapshot = data[:ndata]
```

## Performance

Benchmark on 1.57M floats:
- **Fortran**: 1.48 seconds
- **Python (scipy)**: 47.36 seconds  
- **Speedup**: **32x faster**

## Files

- `reader.f90` - Main Fortran implementation
- `Makefile` - Build automation
- `__init__.py` - Python package initialization
- `fortran_reader*.so` - Compiled extension (created by build)

## Troubleshooting

**ImportError: No module named 'meson'**
```bash
pip install meson ninja meson-python
```

**Compilation fails**
```bash
# Check compiler
gfortran --version

# Check numpy
python -c "import numpy; print(numpy.__version__)"

# Try specifying compiler explicitly
FC=gfortran make
```
