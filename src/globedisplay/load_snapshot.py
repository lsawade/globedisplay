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
import sys
import numpy as np

# Always import FortranFile for fallback
try:
    from scipy.io import FortranFile
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# Try to import Fortran reader - handle both package and script modes
FORTRAN_AVAILABLE = False
try:
    from .fortran import fortran_reader
    FORTRAN_AVAILABLE = True
except (ImportError, ValueError):
    # If relative import fails, try absolute import (when run as script)
    try:
        # Add parent directory to path if running as script
        if __name__ == "__main__":
            script_dir = os.path.dirname(os.path.abspath(__file__))
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
        from fortran import fortran_reader
        FORTRAN_AVAILABLE = True
    except ImportError:
        pass

if not FORTRAN_AVAILABLE and not SCIPY_AVAILABLE:
    raise ImportError("Neither Fortran reader nor scipy.io.FortranFile is available!")

if not FORTRAN_AVAILABLE:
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


if __name__ == "__main__":
    import sys
    import time
    
    # Example usage
    if len(sys.argv) < 3:
        sys.exit("Usage: load_snapshot.py <output_directory> <timestep>")
    
    output_dir = sys.argv[1]
    timestep = int(sys.argv[2])
    
    print(f"Fortran reader available: {FORTRAN_AVAILABLE}")
    print(f"Loading from: {output_dir}")
    print(f"Timestep: {timestep}\n")
    
    # Time coordinate loading
    t0 = time.time()
    coordinates = load_coordinates(output_dir)
    t1 = time.time()
    print(f"Coordinates loaded in {t1-t0:.4f} seconds")
    
    # Time snapshot loading
    t0 = time.time()
    snapshot = load_snapshot(output_dir, timestep)
    t1 = time.time()
    print(f"Snapshot loaded in {t1-t0:.4f} seconds")
    
    print(f"\nCoordinates shape: {coordinates.shape}")
    print(f"First 5 coordinates:\n{coordinates[:5]}")
    print(f"\nSnapshot shape: {snapshot.shape}")
    print(f"First 5 snapshot values: {snapshot[:5]}")
    print(f"Snapshot range: [{snapshot.min():.6e}, {snapshot.max():.6e}]")
    
    
    
    # Optional plotting
    try:
        import matplotlib.pyplot as plt    
           
        if coordinates.shape[0] != snapshot.shape[0]:
            print(f"\nWarning: Shape mismatch - coords: {coordinates.shape[0]}, snapshot: {snapshot.shape[0]}")
            print("Skipping plot")
        else:
          
            print("\nInterpolating to grid...")
            t0 = time.time()
            # interpolate to 2d grid for faster visualization
            X, Y = np.meshgrid(
                np.linspace(-180, 180, 3840),
                np.linspace(-90, 90, 1920)
            )
            from scipy.interpolate import griddata
            # grid_snapshot = griddata(coordinates, snapshot, (X, Y), method='nearest')
            t1 = time.time()
            print(f"Grid interpolation completed in {t1-t0:.4f} seconds")
            
            print("\nCreating plot...")
            t0 = time.time()
            plt.figure(figsize=(12, 6))
            cm = plt.get_cmap('RdGy')
            cm.set_bad(color='white', alpha=0)
            plt.scatter(coordinates[:,0], coordinates[:,1], c=snapshot, cmap='RdGy', s=1, vmin=-1.0, vmax=1.0)
            # plt.imshow(grid_snapshot, extent=(-180, 180, -90, 90), cmap='RdGy', origin='lower',
            #            alpha=grid_snapshot**2)
            plt.colorbar(label='Amplitude')
            plt.xlabel('Longitude')
            plt.ylabel('Latitude')
            plt.title(f'Snapshot at timestep {timestep}')
            t1 = time.time()
            print(f"Plot created in {t1-t0:.4f} seconds")
            
            print("Saving plot...")
            t0 = time.time()
            plt.savefig("snapshot.png", dpi=300, bbox_inches='tight')
            t1 = time.time()
            print(f"Plot saved to snapshot.png in {t1-t0:.4f} seconds")
    except ImportError:
        print("\nMatplotlib not available, skipping plot")

  
  