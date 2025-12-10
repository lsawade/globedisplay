"""
Fast Fortran-based loader for SPECFEM binary files.

To compile the Fortran extension:
    cd src/globedisplay/fortran
    make
    
Or manually:
    cd src/globedisplay/fortran
    f2py -c reader.f90 -m fortran_reader
    
This will create fortran_reader.*.so that can be imported in Python.
"""

import os
import numpy as np

# Always import FortranFile for fallback
try:
    from scipy.io import FortranFile
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from .fortran import fortran_reader
    FORTRAN_AVAILABLE = True
except ImportError:
    FORTRAN_AVAILABLE = False
    if not SCIPY_AVAILABLE:
        raise ImportError("Neither Fortran reader nor scipy.io.FortranFile is available!")
    import warnings
    warnings.warn("Fortran reader not compiled. Using slower Python fallback. "
                  "Compile with: cd src/globedisplay/fortran && make")


def load_coordinates_fortran(output_files: str) -> np.ndarray:
    """
    Load coordinates using compiled Fortran reader (fast).
    
    Parameters
    ----------
    output_files : str
        Path to the directory containing the coordinate file.
        
    Returns
    -------
    np.ndarray
        2D array of shape (N, 2) with x,y coordinates.
    """
    if not FORTRAN_AVAILABLE:
        raise ImportError("Fortran reader not available. Compile first.")
        
    coordinate_file = os.path.join(output_files, "bin_movie.xy")
    
    if not os.path.isfile(coordinate_file):
        raise FileNotFoundError(f"Coordinate file not found: {coordinate_file}")
    
    # Estimate max size (generous buffer)
    file_size = os.path.getsize(coordinate_file)
    max_floats = file_size // 4 * 2  # Generous estimate
    
    # Read all data
    data, ndata = fortran_reader.read_fortran_unformatted(coordinate_file, max_floats)
    
    # Reshape to coordinates
    coords = data[:ndata].reshape(-1, 2)
    
    return coords


def load_snapshot_fortran(output_files: str, timestep: int) -> np.ndarray:
    """
    Load snapshot using compiled Fortran reader (fast).
    
    Parameters
    ----------
    output_files : str
        Path to the directory containing snapshot files.
    timestep : int
        The timestep number to load.
        
    Returns
    -------
    np.ndarray
        1D array of snapshot values.
    """
    if not FORTRAN_AVAILABLE:
        raise ImportError("Fortran reader not available. Compile first.")
        
    filename = os.path.join(output_files, f"bin_movie_{timestep:0>6}.d")
    
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Snapshot file not found: {filename}")
    
    # Estimate max size (generous buffer)
    file_size = os.path.getsize(filename)
    max_floats = file_size // 4 * 2  # Generous estimate
    
    # Read all data
    data, ndata = fortran_reader.read_fortran_unformatted(filename, max_floats)
    
    return data[:ndata]


def load_coordinates(output_files: str, precision=np.float32, use_fortran=True) -> np.ndarray:
    """
    Load coordinates with automatic fallback.
    
    Parameters
    ----------
    output_files : str
        Path to the directory containing the coordinate file.
    precision : data-type, optional
        The desired data-type (only used in Python fallback).
    use_fortran : bool, optional
        Try to use Fortran reader if available.
        
    Returns
    -------
    np.ndarray
        2D array of shape (N, 2) with x,y coordinates.
    """
    if use_fortran and FORTRAN_AVAILABLE:
        return load_coordinates_fortran(output_files)
    
    # Fallback to Python implementation
    coordinate_file = os.path.join(output_files, "bin_movie.xy")
    
    if not os.path.isfile(coordinate_file):
        raise FileNotFoundError(f"Coordinate file not found: {coordinate_file}")

    records = []
    with FortranFile(coordinate_file, 'r') as f:
        try:
            while True:
                records.append(f.read_reals(precision))
        except:
            pass
    
    coords = np.concatenate(records) if len(records) > 1 else records[0]
    coords = coords.reshape(-1, 2)
    return coords


def load_snapshot(output_files: str, timestep: int, precision=np.float32, 
                  use_fortran=True) -> np.ndarray:
    """
    Load snapshot with automatic fallback.
    
    Parameters
    ----------
    output_files : str
        Path to the directory containing snapshot files.
    timestep : int
        The timestep number to load.
    precision : data-type, optional
        The desired data-type (only used in Python fallback).
    use_fortran : bool, optional
        Try to use Fortran reader if available.
        
    Returns
    -------
    np.ndarray
        1D array of snapshot values.
    """
    if use_fortran and FORTRAN_AVAILABLE:
        return load_snapshot_fortran(output_files, timestep)
    
    # Fallback to Python implementation
    filename = os.path.join(output_files, f"bin_movie_{timestep:0>6}.d")

    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Snapshot file not found: {filename}")
    
    records = []
    with FortranFile(filename, 'r') as f:
        try:
            while True:
                records.append(f.read_reals(precision))
        except:
            pass
    
    loaded_snapshot = np.concatenate(records) if len(records) > 1 else records[0]
    return loaded_snapshot
