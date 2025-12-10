#!/usr/bin/env python3
"""
Generate global map with SPECFEM wavefield overlay using Cartopy + Matplotlib.

This script loads SPECFEM binary snapshots and plots them on a global map
using Cartopy with topography and coastlines. Uses pcolormesh for fast rendering.

Output: 3840 x 1920 pixels, equirectangular projection
"""
import os
import sys
import glob
import time
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LightSource
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.interpolate import griddata
import pygmt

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


# Output settings
DPI = 300
OUTPUT_WIDTH = 3840
OUTPUT_HEIGHT = 1920
OUTPUT_FILE = "global_wavefield.png"

# Define terrain (land) colormap
from matplotlib.colors import LinearSegmentedColormap
TERRAIN_COLORS = [
    '#1a5f1a',  # dark green (lowlands)
    '#3d8c3d',  # green
    '#7ab87a',  # light green  
    '#c4d4a0',  # tan
    '#e8dcc0',  # light tan
    '#f5f5f5',  # near white (high elevation)
]
TERRAIN_CMAP = LinearSegmentedColormap.from_list('terrain_land', TERRAIN_COLORS, N=256)

# Define bathymetry (ocean) colormap - deep blue to light blue
BATHYMETRY_COLORS = [
    '#08306b',  # very deep ocean (dark blue)
    '#08519c',  # deep ocean
    '#2171b5',  # mid-deep ocean
    '#4292c6',  # mid ocean
    '#6baed6',  # shallow-mid ocean
    '#9ecae1',  # shallow ocean
    '#c6dbef',  # very shallow (light blue)
    '#deebf7',  # coastal (very light blue)
]
BATHYMETRY_CMAP = LinearSegmentedColormap.from_list('bathymetry', BATHYMETRY_COLORS, N=256)


def parse_timesteps(timestep_arg: str) -> list[int]:
    """Parse timestep argument into a list of integers.

    Supported formats:
      - Single value: "7500"
      - Comma-separated: "1000,2000,3000"
      - Range with step: "1000:5000:500"  (start:end:step, inclusive)
      - Range without step: "1000:5000"   (step defaults to 1)
      - "all" to process all available timesteps
    """
    timesteps: list[int] = []
    for part in timestep_arg.split(","):
        part = part.strip()

        if ":" in part:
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
            files = glob.glob(os.path.join(sys.argv[1], "bin_movie_*.bin"))
            for f in files:
                basename = os.path.basename(f)
                timestep_str = basename.replace("bin_movie_", "").replace(".bin", "")
                timesteps.append(int(timestep_str))
        else:
            timesteps.append(int(part))
    return sorted(timesteps)


def load_coordinates_mpi(output_files: str) -> np.ndarray:
    """Load coordinates on root and broadcast to all ranks."""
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


def load_topography_data() -> xr.DataArray:
    """Load topography data using PyGMT's built-in earth relief datasets.
    
    Returns an xarray DataArray with lat/lon coordinates.
    """
    rprint("-- Loading topography data (earth_relief_02m via PyGMT)...")
    topography = pygmt.datasets.load_earth_relief(
        resolution="02m", 
        region=[-180.0, 180.0, -90.0, 90.0]
    )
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

    t0 = time.time()
    data = comm.bcast(data, root=0)
    lat = comm.bcast(lat, root=0)
    lon = comm.bcast(lon, root=0)
    rprint(f"  - Broadcasting topography done in {time.time() - t0:.4f} seconds")

    topo = xr.DataArray(
        data,
        coords=[lat, lon],
        dims=["lat", "lon"],
    )
    rprint(f"  - Topography shape: {topo.shape}\n")
    return topo


def wrap_longitude(lon: np.ndarray) -> np.ndarray:
    """Fix longitude values to be within [-180, 180]."""
    lon_fixed = lon.copy()
    lon_fixed[lon_fixed > 180.0] -= 360.0
    lon_fixed[lon_fixed < -180.0] += 360.0
    return lon_fixed


def create_cyclic_wavefield_grid(coordinates: np.ndarray, snapshot: np.ndarray) -> tuple:
    """Create a cyclic grid of the wavefield data for global mapping."""
    lon = coordinates[:, 0]
    lat = coordinates[:, 1]

    # Sides
    side_east_mask = lon > 175.0
    side_west_mask = lon < -175.0
    side_north_mask = lat > 85.0
    side_south_mask = lat < -85.0

    # Corners
    corner_ne_mask = (0 <= lon) & (lon < 5.0) & (lat > 85.0)
    corner_nw_mask = (-5.0 <= lon) & (lon < 0.0) & (lat > 85.0)
    corner_se_mask = (0 <= lon) & (lon < 5.0) & (lat < -85.0)
    corner_sw_mask = (-5.0 <= lon) & (lon < 0.0) & (lat < -85.0)

    cyclic_coordinates = coordinates.copy()
    cyclic_snapshot = snapshot.copy()

    # Sides
    cyclic_coordinates = np.vstack((
        cyclic_coordinates,
        np.column_stack((lon[side_east_mask] - 360.0, lat[side_east_mask])),
        np.column_stack((lon[side_west_mask] + 360.0, lat[side_west_mask])),
        np.column_stack((wrap_longitude(lon[side_north_mask] + 180), 180 - lat[side_north_mask])),
        np.column_stack((wrap_longitude(lon[side_south_mask] + 180), -180 - lat[side_south_mask])),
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
        np.column_stack((lon[corner_ne_mask] + 180.0, 180.0 - lat[corner_ne_mask])),
        np.column_stack((lon[corner_se_mask] + 180.0, -180.0 - lat[corner_se_mask])),
        np.column_stack((lon[corner_nw_mask] + 180.0 - 360.0, 180.0 - lat[corner_nw_mask])),
        np.column_stack((lon[corner_sw_mask] + 180.0 - 360.0, -180.0 - lat[corner_sw_mask])),
    ))
    cyclic_snapshot = np.hstack((
        cyclic_snapshot,
        snapshot[corner_ne_mask],
        snapshot[corner_se_mask],
        snapshot[corner_nw_mask],
        snapshot[corner_sw_mask],
    ))

    return cyclic_coordinates, cyclic_snapshot


def wavefield_to_grid(coordinates: np.ndarray, snapshot: np.ndarray) -> tuple:
    """Convert scattered wavefield data to a regular grid."""
    t_grid = time.time()

    cyclic_coordinates, cyclic_snapshot = create_cyclic_wavefield_grid(coordinates, snapshot)

    ddeg = 1.0 / 12.0  # 5 arc-minutes
    xlon = np.arange(-180, 180 + ddeg * 1.1, ddeg)
    xlat = np.arange(-90, 90 + ddeg * 1.1, ddeg)
    LON, LAT = np.meshgrid(xlon, xlat)

    rprint(f"   -> Interpolating to grid ({LON.shape[1]} x {LON.shape[0]})...")

    grid = griddata(
        points=cyclic_coordinates,
        values=cyclic_snapshot,
        xi=(LON, LAT),
        method='nearest'
    )
    rprint(f"   - Grid created in {time.time() - t_grid:.4f} seconds")

    return xlon, xlat, grid


def create_figure_and_axes():
    """Create matplotlib figure with Cartopy axes."""
    # Calculate figure size in inches
    fig_width = OUTPUT_WIDTH / DPI
    fig_height = OUTPUT_HEIGHT / DPI

    fig = plt.figure(figsize=(fig_width, fig_height), dpi=DPI)
    
    # PlateCarree for equirectangular projection
    ax = fig.add_axes([0, 0, 1, 1], projection=ccrs.PlateCarree())
    ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
    ax.set_frame_on(False)

    return fig, ax


def add_basemap(ax, topography: xr.DataArray = None, add_topo: bool = True):
    """Add base layers to the map."""
    rprint("-- Adding basemap layers...")

    # Ocean color (white)
    ax.add_feature(cfeature.OCEAN, facecolor='white', zorder=0)

    if add_topo and topography is not None:
        rprint("   - Adding shaded topography and bathymetry...")
        
        # Get data from xarray
        lon = topography.coords['lon'].values
        lat = topography.coords['lat'].values
        elev = topography.values
        
        # Create shaded relief
        ls = LightSource(azdeg=315, altdeg=45)
        
        # Create hillshade
        hillshade = ls.hillshade(elev, vert_exag=0.1, dx=1, dy=1)
        
        # Masks for land and ocean
        land_mask = elev > 0
        ocean_mask = elev <= 0
        
        # --- Bathymetry (ocean) ---
        rprint("   - Adding bathymetry...")
        bathy_norm = mcolors.Normalize(vmin=-8000, vmax=0)
        bathy_rgba = BATHYMETRY_CMAP(bathy_norm(np.clip(elev, -8000, 0)))
        
        # Modulate by hillshade (subtle for ocean)
        for i in range(3):
            bathy_rgba[..., i] = bathy_rgba[..., i] * (0.7 + 0.3 * hillshade)
        
        # Set land to transparent, ocean semi-transparent
        bathy_rgba[land_mask, 3] = 0
        bathy_rgba[ocean_mask, 3] = 0.3
        
        ax.imshow(
            bathy_rgba,
            extent=[lon.min(), lon.max(), lat.min(), lat.max()],
            transform=ccrs.PlateCarree(),
            origin='lower',
            zorder=1,
            interpolation='bilinear'
        )
        
        # --- Terrain (land) ---
        rprint("   - Adding terrain...")
        terrain_norm = mcolors.Normalize(vmin=0, vmax=6000)
        terrain_rgba = TERRAIN_CMAP(terrain_norm(np.clip(elev, 0, 6000)))
        
        # Modulate by hillshade
        for i in range(3):
            terrain_rgba[..., i] = terrain_rgba[..., i] * (0.3 + 0.7 * hillshade)
        
        # Set ocean to transparent, land semi-transparent
        terrain_rgba[ocean_mask, 3] = 0
        terrain_rgba[land_mask, 3] = 0.25
        
        ax.imshow(
            terrain_rgba,
            extent=[lon.min(), lon.max(), lat.min(), lat.max()],
            transform=ccrs.PlateCarree(),
            origin='lower',
            zorder=2,
            interpolation='bilinear'
        )
        
        # Ice sheets in white (Antarctica and Greenland)
        rprint("   - Adding ice sheets (Antarctica, Greenland)...")
        # Use high-latitude mask for ice - approximate
        # For precise ice coverage, consider using Natural Earth shapefiles
        
    else:
        ax.add_feature(cfeature.LAND, facecolor='#DDDDDD', zorder=1)

    # Coastlines (thin, subtle)
    # ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='#888888', zorder=5)


def add_wavefield_pcolormesh(ax, xlon: np.ndarray, xlat: np.ndarray, 
                              grid: np.ndarray, snapshot: np.ndarray):
    """Add wavefield overlay using pcolormesh (fast!)."""
    rprint("-- Adding wavefield overlay with pcolormesh...")
    t0 = time.time()

    vmax = np.abs(snapshot).max()
    if vmax == 0:
        vmax = 1.0

    # Create a custom colormap: blue-white-red (polar)
    cmap = plt.cm.seismic  # or 'RdBu_r', 'coolwarm'

    # Create alpha mask based on amplitude
    # Higher amplitude = more opaque
    alpha = np.abs(grid) / vmax
    alpha = np.clip(alpha, 0, 1)
    
    # Apply threshold - make small amplitudes transparent
    threshold = 0.05
    alpha[alpha < threshold] = 0
    
    # Scale alpha for visibility (boost mid-range values)
    alpha = np.power(alpha, 0.5)  # Square root to boost visibility
    alpha = np.clip(alpha * 0.85, 0, 0.85)  # Cap at 85% opacity

    # Normalize grid values
    norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)

    # Get RGBA from colormap
    rgba = cmap(norm(grid))
    rgba[..., 3] = alpha  # Set alpha channel

    rprint(f"   - Colormap range: ±{vmax:.6e}")

    # Plot with pcolormesh using RGBA
    mesh = ax.pcolormesh(
        xlon, xlat, rgba[:-1, :-1],  # pcolormesh needs N-1 for cell-based
        transform=ccrs.PlateCarree(),
        zorder=10,
        rasterized=True  # Important for PDF/vector output
    )

    # Alternative: use imshow for even faster rendering
    # ax.imshow(rgba, extent=[-180, 180, -90, 90], 
    #           transform=ccrs.PlateCarree(), origin='lower', zorder=10)

    rprint(f"   - Wavefield plotted in {time.time() - t0:.4f} seconds")

    return mesh


def add_wavefield_imshow(ax, xlon: np.ndarray, xlat: np.ndarray,
                         grid: np.ndarray, snapshot: np.ndarray):
    """Add wavefield overlay using imshow (fastest!)."""
    rprint("-- Adding wavefield overlay with imshow...")
    t0 = time.time()

    vmax = np.abs(snapshot).max()
    if vmax == 0:
        vmax = 1.0

    cmap = plt.cm.seismic

    # Create alpha mask
    alpha = np.abs(grid) / vmax
    threshold = 0.05
    alpha[alpha < threshold] = 0
    alpha = np.power(alpha, 0.5)
    alpha = np.clip(alpha * 0.85, 0, 0.85)

    norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
    rgba = cmap(norm(grid))
    rgba[..., 3] = alpha

    rprint(f"   - Colormap range: ±{vmax:.6e}")

    ax.imshow(
        rgba,
        extent=[xlon.min(), xlon.max(), xlat.min(), xlat.max()],
        transform=ccrs.PlateCarree(),
        origin='lower',
        zorder=10,
        interpolation='nearest'
    )

    rprint(f"   - Wavefield plotted in {time.time() - t0:.4f} seconds")


def save_figure(fig, timestep: int, output_dir: str):
    """Save the figure to disk."""
    output_file = f"global_wavefield_{timestep:06d}.png"
    full_path = os.path.join(output_dir, output_file)
    print(f"-- [RANK {RANK:03d}] Saving to {full_path}...")
    
    fig.savefig(full_path, dpi=DPI, bbox_inches='tight', pad_inches=0,
                facecolor='white', edgecolor='none')
    plt.close(fig)


def process_timestep(timestep: int, output_files_dir: str, out_dir: str,
                     coordinates: np.ndarray, topography: xr.DataArray = None,
                     add_topo: bool = True):
    """Process a single timestep: load data, create plot, save."""
    t_start = time.time()

    # Load snapshot
    rprint(f"  Loading snapshot {timestep}...")
    snapshot = load_snapshot(output_files_dir, timestep)
    rprint(f"    - Range: [{snapshot.min():.6e}, {snapshot.max():.6e}]")

    # Grid the wavefield
    xlon, xlat, grid = wavefield_to_grid(coordinates, snapshot)

    # Create figure
    fig, ax = create_figure_and_axes()

    # Add basemap
    add_basemap(ax, topography=topography, add_topo=add_topo)

    # Add wavefield (use imshow for speed, pcolormesh for quality)
    add_wavefield_imshow(ax, xlon, xlat, grid, snapshot)

    # Save
    save_figure(fig, timestep, out_dir)

    return time.time() - t_start


def main():
    if len(sys.argv) < 4:
        sys.exit(
            "Usage: plot_cartopy.py <output_files_dir> <timesteps> <output_directory>\n\n"
            "  -- timesteps: single (7500), comma-separated (1000,2000), range (1000:5000:500), or 'all'"
        )

    output_files_dir = sys.argv[1]
    all_timesteps = parse_timesteps(sys.argv[2])
    out_dir = sys.argv[3]

    os.makedirs(out_dir, exist_ok=True)

    # Distribute timesteps across MPI ranks
    my_timesteps = all_timesteps[RANK::SIZE]

    rprint(f"Fortran reader available: {FORTRAN_AVAILABLE}")
    rprint(f"Total timesteps: {len(all_timesteps)}, MPI ranks: {SIZE}")

    if SIZE > 1:
        for r in range(SIZE):
            ts = all_timesteps[r::SIZE]
            rprint(f"  Rank {r}: {len(ts)} timesteps")

    if len(my_timesteps) == 0:
        rprint(f"Rank {RANK}: No timesteps to process, exiting.")
        return

    # Load coordinates once
    coordinates = load_coordinates_mpi(output_files_dir)

    # Load topography once (expensive, broadcast via MPI)
    add_topo = True
    topography = None
    if add_topo:
        topography = load_topography_data_mpi(COMM)

    # Process timesteps
    for idx, timestep in enumerate(my_timesteps):
        rprint(f"\n=== Timestep {timestep:06d} ({idx + 1}/{len(my_timesteps)}) ===")
        
        elapsed = process_timestep(timestep, output_files_dir, out_dir, 
                                   coordinates, topography=topography,
                                   add_topo=add_topo)
        
        print(f"[Rank {RANK}] Timestep {timestep} completed in {elapsed:.2f}s")

    # Synchronize
    if COMM is not None:
        COMM.Barrier()
    
    rprint("\nAll done!")


if __name__ == "__main__":
    main()
