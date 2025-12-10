#!/usr/bin/env python3
"""
Generate global map with SPECFEM wavefield overlay.

This script loads SPECFEM binary snapshots and plots them on a global map
using PyGMT with topography and coastlines.

Output: 3840 x 1920 pixels, equirectangular projection
"""
import os
GMT_USERDIR='/scratch/gpfs/TROMP/lsawade/gmt/user'
GMT_DATADIR = '/scratch/gpfs/TROMP/lsawade/gmt/data'
GMT_CACHEDIR = '/scratch/gpfs/TROMP/lsawade/gmt/cache'
GMT_TMPDIR = '/scratch/gpfs/TROMP/lsawade/gmt/tmp'

if not os.path.exists(GMT_TMPDIR):
    os.makedirs(GMT_TMPDIR, exist_ok=True)
if not os.path.exists(GMT_CACHEDIR):
    os.makedirs(GMT_CACHEDIR, exist_ok=True)
if not os.path.exists(GMT_DATADIR):
    os.makedirs(GMT_DATADIR, exist_ok=True)
os.environ['GMT_USERDIR'] = GMT_USERDIR
os.environ['GMT_DATADIR'] = GMT_DATADIR
os.environ['GMT_CACHEDIR'] = GMT_CACHEDIR
os.environ['GMT_TMPDIR'] = GMT_TMPDIR

import sys
import glob
import time
import typing as tp
import pygmt
import numpy as np
import xarray as xr
from scipy.interpolate import griddata
from load_snapshot import load_coordinates, load_snapshot, FORTRAN_AVAILABLE





# MPI setup (optional - falls back to serial if mpi4py not available)
try:
    from mpi4py import MPI  # type: ignore
    COMM = MPI.COMM_WORLD
    RANK = COMM.Get_rank()
    SIZE = COMM.Get_size()
    IS_ROOT = RANK == 0
except Exception:
    COMM = None
    RANK = 0
    SIZE = 1
    IS_ROOT = True


def rprint(*args, **kwargs):
    """Root-only print to avoid clutter when running under MPI."""
    if IS_ROOT:
        print(*args, **kwargs)


DPI = 300
OUTPUT_WIDTH = 3840
OUTPUT_HEIGHT = 1920
OUTPUT_FILE = "global_wavefield.png"


def parse_timesteps(timestep_arg: str) -> list[int]:
    """Parse timestep argument into a list of integers.

    Supported formats:
      - Single value: "7500"
      - Comma-separated: "1000,2000,3000"
      - Range with step: "1000:5000:500"  (start:end:step, inclusive)
      - Range without step: "1000:5000"   (step defaults to 1)
    """
    timesteps: list[int] = []
    for part in timestep_arg.split(","):
        part = part.strip()
        
        if ":" in part:
            # Range notation
            pieces = part.split(":")
            if len(pieces) == 2:
                start, end = int(pieces[0]), int(pieces[1])
                step = 1
            elif len(pieces) == 3:
                start, end, step = int(pieces[0]), int(pieces[1]), int(pieces[2])
            else:
                raise ValueError(f"Invalid range format: {part}")
            timesteps.extend(range(start, end + 1, step))
            
        elif "all" in part.lower():
            # Load all available timesteps
            files = glob.glob(os.path.join(sys.argv[1], "bin_movie_*.bin"))
            for f in files:
                basename = os.path.basename(f)
                timestep_str = basename.replace("bin_movie_", "").replace(".bin", "")
                timesteps.append(int(timestep_str))
        else:
            timesteps.append(int(part))
    return timesteps


def main():
    if len(sys.argv) < 4:
        sys.exit(
            "Usage: plot_map.py <output_files_dir> <timesteps> <output_directory>\n\n"
            "  -- timesteps format: single (7500), comma-separated (1000,2000), range (1000:5000:500), or 'all'"
        )

    output_files_dir = sys.argv[1]
    all_timesteps = parse_timesteps(sys.argv[2])
    out_dir = sys.argv[3]

    os.makedirs(out_dir, exist_ok=True)

    # Distribute timesteps across MPI ranks
    my_timesteps = all_timesteps[RANK::SIZE]  # Round-robin distribution

    rprint(f"Fortran reader available: {FORTRAN_AVAILABLE}")
    rprint(f"Total timesteps: {len(all_timesteps)}, MPI ranks: {SIZE}")
    
    if SIZE > 1:
        for r in range(SIZE):
            ts = all_timesteps[r::SIZE]
            rprint(f"  Rank {r}: {len(ts)} timesteps")

    if len(my_timesteps) == 0:
        rprint(f"Rank {RANK}: No timesteps to process, exiting.")
        return

    # Load coordinates once (shared across all timesteps)
    coordinates = load_coordinates_mpi(output_files_dir)

    # Load topography once (expensive, broadcast via MPI)
    topo = True  # Set to True to add topography (slow download first time)
    topography = None
    if topo:
        topography = load_topography_data_mpi(COMM)

    # Each rank processes its own subset of timesteps
    for idx, timestep in enumerate(my_timesteps):
        rprint(f"Processing timestep {timestep:0>6d}: ({idx + 1}-{idx+SIZE}/{len(all_timesteps)})")
        t_start = time.time()

        # Load snapshot for this timestep
        snapshot = load_snapshot(output_files_dir, timestep)

        # Create figure
        fig = create_basemap()

        # Add base layers
        if topo and topography is not None:
            add_topography(fig, topography)
        else:
            add_coastlines(fig)

        # Add wavefield overlay
        add_wavefield(fig, coordinates, snapshot, timestep)

        # Each rank saves its own figures (no root-only restriction)
        save_figure(fig, timestep, out_dir)

        print(f"[Rank {RANK}] Timestep {timestep} completed in {time.time() - t_start:.2f}s")

        rprint(f"  Completed in {time.time() - t_start:.2f} seconds\n")
    
    if COMM is not None:
        COMM.Barrier()

def load_coordinates_mpi(output_files: str) -> np.ndarray:
    """Load coordinates on root and broadcast to all ranks.

    When mpi4py is unavailable, falls back to serial loading.
    """
    rprint("Loading/Broadcasting coordinates...")
    
    if COMM is None:
        return load_coordinates(output_files)

    if IS_ROOT:
        rprint("-- Loading coordinates (root only, will broadcast)...")
        coords = load_coordinates(output_files)
    else:
        coords = None

    t0 = time.time()
    coords = COMM.bcast(coords, root=0)
    rprint(f"  - Broadcasting coordinates done in {time.time() - t0:.4f} seconds")
    rprint(f"  - Shape: {coords.shape}\n")
    
    return coords

def create_basemap() -> pygmt.Figure:
    """
    Create a base PyGMT figure with specified size.
    """
    INCH_PER_PIXEL = 1.0 / DPI
    
    # Removing a pixel to avoid the extra output pixel
    OUTPUT_WIDTH_INCH = OUTPUT_WIDTH / DPI - INCH_PER_PIXEL # Assuming 300 dpi

    projection = f"Q0/{OUTPUT_WIDTH_INCH}i"  # Use full precision, not rounded
    region = [-180.0, 180.0, -90.0, 90.0]

    rprint(f"-- Creating basemap")
    rprint(f"   - output size {OUTPUT_WIDTH:.0f} x {OUTPUT_HEIGHT:.0f} pixels at {DPI} dpi...")
    rprint(f"     -> size {OUTPUT_WIDTH_INCH:.2f} inches wide...")
    rprint(f"     -> projection: {projection}")
    rprint(f'     -> region:     {region}')
    
    fig = pygmt.Figure()
    
    # fig.basemap(region=[-180, 180, -90, 90], projection=f"Q/{OUTPUT_WIDTH_INCH:.1f}i", )
    fig.coast(
        region=region, projection=projection, frame=False,
        shorelines=False,
        area_thresh=1000,
        land="#FFFFFF", water="#FFFFFF")
    return fig

def add_coastlines(fig: pygmt.Figure):
    """
    Add coastlines to the figure.
    """

    rprint("-- Adding land (gray) and water (white)")
    
    fig.coast(
        shorelines=False,
        area_thresh=1000,
        land="#DDDDDD", water="#FFFFFF"
    )


    
def load_topography_data() -> xr.DataArray:
    """
    Load ice sheet and topography data using PyGMT's built-in datasets.
    """
    rprint("-- Loading topography data (earth_relief_02m)...")
    topography = pygmt.datasets.load_earth_relief(resolution="02m", region=[-180.0, 180.0, -90.0, 90.0])
    return topography


def load_topography_data_mpi(comm) -> xr.DataArray:
    """Load topography on root and broadcast to all ranks.

    When mpi4py is unavailable, falls back to serial loading.
    """
    if comm is None:
        return load_topography_data()

    if IS_ROOT:
        rprint("-- Loading topography (root only, will broadcast)...")
        topo_da = load_topography_data()
        data = topo_da.values
        lat = topo_da.coords["lat"].values
        lon = topo_da.coords["lon"].values
    else:
        data = None
        lat = None
        lon = None

    data = comm.bcast(data, root=0)
    lat = comm.bcast(lat, root=0)
    lon = comm.bcast(lon, root=0)
    
    topo = xr.DataArray(
        data,
        coords=[lat, lon],
        dims=["lat", "lon"],
    )
    return topo


def add_topography(fig: pygmt.Figure, topography: xr.DataArray):
    """
    Simplest method: Use DCW to overlay Antarctica and parts of Greenland in white.
    """

    rprint("-- Adding topography (earth_relief_02m)")

    fig.grdimage(
        grid=topography,
        cmap="geo",
        shading=True,
        frame=False,
        transparency=60
    )

    # 2. Overlay ice sheets in semi-transparent white
    add_ice_sheets(fig)


def add_ice_sheets(fig: pygmt.Figure):
    # 2. Overlay Antarctica in white
    rprint("   - Overlaying Antarctica ice sheet (white)...")
    fig.coast(
        dcw="AQ+gwhite",  # Antarctica = white
        area_thresh=1000,  # Ignore small islands
    )

    # 3. Overlay Greenland in white
    rprint("   - Overlaying Greenland ice sheet (white)...")
    fig.coast(
        dcw="GL+gwhite",  # Greenland = white
        area_thresh=1000,
    )

def wrap_longitude(lon: np.ndarray) -> np.ndarray:
    """
    Fix longitude values to be within [-180, 180].
    
    Parameters
    ----------
    lon : np.ndarray
        Array of longitude values.
        
    Returns
    -------
    np.ndarray
        Fixed longitude values.
    """
    lon_fixed = lon.copy()
    lon_fixed[lon_fixed > 180.0] -= 360.0
    lon_fixed[lon_fixed < -180.0] += 360.0
    return lon_fixed

def create_cyclic_wavefield_grid(coordinates: np.ndarray, snapshot: np.ndarray) -> np.ndarray:
    """
    Create a cyclic grid of the wavefield data for global mapping. Since the 
    data is stored point wise we only need to append in addition to the original data:
    
    Sides:
    - points in range lon e (170 , 180) -> lon -360
    - points in range lon e (-180 , -170) -> lon + 360
    - points in range lat e ( 80 ,  90) -> lat -180
    - points in range lat e (-90 , -80) -> lat +180
    
    Corners:
    - points in range lon e (170 , 180) and lat e ( 80 ,  90) -> lon -360 , lat -180
    - points in range lon e (170 , 180) and lat e (-90 , -80) -> lon -360 , lat +180
    - points in range lon e (-180 , -170) and lat e ( 80 ,  90) -> lon +360 , lat -180
    - points in range lon e (-180 , -170) and lat e (-90 , -80) -> lon +360 , lat +180
    

    Parameters
    ----------
    coordinates : np.ndarray
        Array of shape (N, 2) with [lon, lat] coordinates.
    snapshot : np.ndarray
        Array of shape (N,) with wavefield amplitude values.
        
    Returns
    -------
    np.ndarray
        Gridded wavefield data.
    """
    rprint(f"   -> Creating cyclic wavefield grid...")
    t0 = time.time()

    lon = coordinates[:, 0]
    lat = coordinates[:, 1]
    
    # Sides
    side_east_mask  = lon >  175.0
    side_west_mask  = lon < -175.0
    side_north_mask = lat >   85.0
    side_south_mask = lat <  -85.0
    
    # The corners are shifted in longitude 180 
    corner_ne_mask = (0 <= lon) & (lon < 5.0) & (lat >  85.0)
    corner_nw_mask = (-5.0 <= lon) & (lon < 0.0) & (lat >  85.0)
    corner_se_mask = (0 <= lon) & (lon < 5.0) & (lat < -85.0)
    corner_sw_mask = (-5.0 <= lon) & (lon < 0.0) & (lat < -85.0)
    
    cyclic_coordinates = coordinates.copy()
    cyclic_snapshot = snapshot.copy()
    
    # Sides
    cyclic_coordinates = np.vstack((
        cyclic_coordinates,
        np.column_stack((lon[side_east_mask] - 360.0, lat[side_east_mask])),
        np.column_stack((lon[side_west_mask] + 360.0, lat[side_west_mask])),
        np.column_stack((wrap_longitude(lon[side_north_mask]+180), 180-lat[side_north_mask])),
        np.column_stack((wrap_longitude(lon[side_south_mask]+180), -180-lat[side_south_mask])),
    ))
    cyclic_snapshot = np.hstack((
        cyclic_snapshot,
        snapshot[side_east_mask],
        snapshot[side_west_mask],
        snapshot[side_north_mask],
        snapshot[side_south_mask],
    ))
    
    # Corners
    cyclic_coordinates = np.vstack((
        cyclic_coordinates,
        # NE corner: apply north flip and east wrap
        np.column_stack((lon[corner_ne_mask] + 180.0,
                         180.0 - lat[corner_ne_mask])),
        # SE corner: apply south flip and east wrap
        np.column_stack((lon[corner_se_mask] + 180.0,
                         -180.0 - lat[corner_se_mask])),
        # NW corner: apply north flip and west wrap
        np.column_stack((lon[corner_nw_mask] + 180.0 - 360.0,
                         180.0 - lat[corner_nw_mask])),
        # SW corner: apply south flip and west wrap
        np.column_stack((lon[corner_sw_mask] + 180.0 - 360.0,
                         -180.0 - lat[corner_sw_mask])),
    ))
    cyclic_snapshot = np.hstack((
        cyclic_snapshot,
        snapshot[corner_ne_mask],
        snapshot[corner_se_mask],
        snapshot[corner_nw_mask],
        snapshot[corner_sw_mask],
    ))
    
    return cyclic_coordinates, cyclic_snapshot
    
def wavefield_to_grid(coordinates: np.ndarray, snapshot: np.ndarray) -> np.ndarray:
    """
    Convert scattered wavefield data to a grid using PyGMT's xyz2grd.
    
    Parameters
    ----------
    coordinates : np.ndarray
        Array of shape (N, 2) with [lon, lat] coordinates.
    snapshot : np.ndarray
        Array of shape (N,) with wavefield amplitude values.
        
    Returns
    -------
    np.ndarray
        Gridded wavefield data.
    """
    t_grid = time.time()
    
    # Create cyclic grid
    cyclic_coordinates, cyclic_snapshot = create_cyclic_wavefield_grid(coordinates, snapshot)
    ddeg = 1.0 / 12.0  # 5 arc-minutes
    xlon = np.arange(-180, 180+ddeg*1.1, ddeg)
    xlat = np.arange(-90, 90+ddeg*1.1, ddeg)
    # Interpolate to grid using griddata
    LON, LAT = np.meshgrid(xlon, xlat)

    rprint(f"   -> Interpolating to grid...")
    rprint(f"      - Total grid points: {snapshot.size}")
    rprint(f"   -> Gridding cyclic {len(cyclic_snapshot)} points...")
    rprint(f"      - Grid extent: lon [{xlon.min()}, {xlon.max()}], lat [{xlat.min()}, {xlat.max()}]")
    rprint(f"      - Grid resolution: {ddeg} degrees")
    rprint(f"      - Grid size: {LON.shape[1]} x {LON.shape[0]} points")
    
    grid = griddata(
        points=cyclic_coordinates,
        values=cyclic_snapshot,
        xi=(LON, LAT),
        method='nearest'
    )
    rprint(f"   - Grid created in {time.time()-t_grid:.4f} seconds")
    
    grid = xr.DataArray(grid, coords=[xlat, xlon], dims=["lat", "lon"])

    return grid

def add_wavefield(fig: pygmt.Figure, coordinates: np.ndarray, 
                  snapshot: np.ndarray, timestep: int):
    """
    Add wavefield overlay to the map using PyGMT.
    
    Parameters
    ----------
    fig : pygmt.Figure
        The figure to add the wavefield to.
    coordinates : np.ndarray
        Array of shape (N, 2) with [lon, lat] coordinates.
    snapshot : np.ndarray
        Array of shape (N,) with wavefield amplitude values.
    timestep : int
        The timestep number for display.
    """
    rprint(f"-- Adding wavefield overlay (timestep {timestep})...")
    t0 = time.time()

    grid = wavefield_to_grid(coordinates, snapshot)

    rprint(f"   - Grid created in {time.time()-t0:.4f} seconds")

    # Create CPT (color palette) for wavefield
    # Use symmetric colormap centered at zero
    vmax = np.abs(snapshot).max()
    if vmax == 0:
        vmax = 1.0  # Avoid division by zero

    rprint(f"   - Creating colormap (range: ±{vmax:.6e})...")
    pygmt.makecpt(
        cmap="polar",
        series=[-vmax, vmax],
        continuous=True,
    )

    # Plot gridded wavefield
    rprint(f"   - Plotting gridded wavefield...")
    
    # Now we want to three 4 levels of transparency:
    NtransparencyLevels = 4
    transparency_values = 100-np.ones(NtransparencyLevels) * 100 / NtransparencyLevels
    vmin = 0.05
    vmax = 1.0
    
    # Logarithmically spaced amplitude thresholds
    amplitude_thresholds = np.logspace(
        np.log10(vmin), np.log10(vmax), NtransparencyLevels, endpoint=False)
    
    # Make amplitude thresolds absolute logarithmic values
    # amplitude_thresholds = [thresh * np.abs(snapshot).max() for thresh in amplitude_thresholds]
    
    for _trans, _amp in zip(transparency_values, amplitude_thresholds):
        rprint(f"     - Setting transparency {_trans:.1f}% for |A| >= {_amp:.6e}")

        # Create varying transparency by setting values to NaN
        # Make low-magnitude values NaN (transparent)
        grid_masked = grid.where(np.abs(grid) > _amp)

        fig.grdimage(
            grid=grid_masked,
            cmap=True,
            nan_transparent=True,  # Make semi-transparent to see topography beneath
            transparency=int(_trans)
        )

    t1 = time.time()
    rprint(f"   - Wavefield plotted in {t1-t0:.4f} seconds")
    
def save_figure(fig: pygmt.Figure, timestep: int = None, output_dir: str = "."):
    output_file = f"global_wavefield_{timestep:06d}.png" if timestep else OUTPUT_FILE
    full_path = os.path.join(output_dir, output_file)
    print(f"-- [RANK {RANK:0>3d}] Saving to {full_path}...")
    fig.savefig(full_path, dpi=DPI, transparent=False, crop=True)

    rprint("Done!")
    rprint(f"\nOutput file: {full_path}")


if __name__ == "__main__":
    # Default: solid white ice
    main()
