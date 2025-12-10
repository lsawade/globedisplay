"""
Fortran extension module for fast SPECFEM binary file reading.

This package provides a compiled Fortran extension that reads
SPECFEM unformatted binary files 30-40x faster than pure Python.

The fortran_reader module is compiled from reader.f90 using f2py.
If not compiled, it will not be available for import.
"""

try:
    from . import fortran_reader
    __all__ = ['fortran_reader']
except ImportError:
    # Not compiled yet - run 'make' in this directory
    __all__ = []
