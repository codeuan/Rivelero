"""Convert an Unreal perspective SceneDepth EXR to an elevation GeoTIFF.

Requires OpenEXR >= 3.3, numpy, rasterio, and scipy. The capture must use
forward depth in centimetres, yaw/roll zero, and pitch -90 degrees.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import OpenEXR
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from scipy.spatial import cKDTree


LOCAL_CRS = CRS.from_wkt(
    'LOCAL_CS["Unreal Engine Local Metres",LOCAL_DATUM["Unreal Engine Origin",0],'
    'UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH]]'
)


def read_depth(path, channel):
    with OpenEXR.File(str(path), separate_channels=True) as exr:
        channels = exr.channels()
        if channel is None:
            channel = next((name for name in ("R", "Y") if name in channels), None)
            if channel is None and len(channels) == 1:
                channel = next(iter(channels))
        if channel not in channels:
            raise ValueError(f"Choose a depth channel from {', '.join(channels)}.")
        depth = np.asarray(channels[channel].pixels)

    if depth.ndim != 2 or min(depth.shape) < 2 or depth.dtype.kind != "f":
        raise ValueError("The depth channel must be a 2D floating-point image.")
    if depth.dtype == np.float16:
        print("The EXR stores half-float depth. Check its precision against Unreal's 5 cm tolerance.")
    return depth.astype(np.float64) / 100, channel


def back_project(depth, capture_cm, fov, max_depth):
    height, width = depth.shape
    tan_half_fov = math.tan(math.radians(fov) / 2)
    x_ratio = ((np.arange(width) + 0.5) * 2 / width - 1) * tan_half_fov
    y_ratio = (1 - (np.arange(height) + 0.5) * 2 / height) * tan_half_fov * height / width
    valid = np.isfinite(depth) & (depth > 0) & (depth <= max_depth)
    distance = np.where(valid, depth, np.nan)
    unreal_x, unreal_y, unreal_z = np.asarray(capture_cm) / 100
    east = unreal_y + distance * x_ratio
    north = unreal_x + distance * y_ratio[:, None]
    return east, north, unreal_z - distance, valid


def sample_surface(east, north, elevation, valid, grid_east, grid_north):
    """Interpolate cell centres from adjacent pixels in the capture."""
    source_rows, source_cols = np.nonzero(valid)
    tree = cKDTree(np.column_stack((east[valid], north[valid])))
    output = np.full(grid_east.shape, -np.inf)
    grid_points = np.column_stack((grid_east.ravel(), grid_north.ravel()))
    _, nearest = tree.query(grid_points)
    rows = source_rows[nearest]
    cols = source_cols[nearest]
    # Check the four image quads touching each nearest depth sample. Keeping
    # image neighbours together avoids interpolating across missing pixels.
    for row_offset, col_offset in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
        quad_rows, quad_cols = rows + row_offset, cols + col_offset
        complete_quad = (
            (quad_rows >= 0) & (quad_cols >= 0)
            & (quad_rows + 1 < east.shape[0]) & (quad_cols + 1 < east.shape[1])
        )
        indices = np.flatnonzero(complete_quad)
        origin_rows = quad_rows[indices, None]
        origin_cols = quad_cols[indices, None]
        for corners in (((0, 0), (0, 1), (1, 1)), ((0, 0), (1, 1), (1, 0))):
            row_offsets, col_offsets = np.transpose(corners)
            source_r = origin_rows + row_offsets
            source_c = origin_cols + col_offsets
            x, y, z = east[source_r, source_c], north[source_r, source_c], elevation[source_r, source_c]
            first_x, second_x = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
            first_y, second_y = y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]
            dx, dy = (grid_points[indices] - np.column_stack((x[:, 0], y[:, 0]))).T
            det = first_x * second_y - first_y * second_x
            with np.errstate(divide="ignore", invalid="ignore"):
                b = (dx * second_y - dy * second_x) / det
                c_weight = (first_x * dy - first_y * dx) / det
            a = 1 - b - c_weight
            inside = (det != 0) & (a >= -1e-9) & (b >= -1e-9) & (c_weight >= -1e-9)
            cells = indices[inside]
            values = a[inside] * z[inside, 0] + b[inside] * z[inside, 1] + c_weight[inside] * z[inside, 2]
            output.flat[cells] = np.maximum(output.flat[cells], values)
    return output


def sample_cell_maxima(east, north, elevation, valid, transform, shape):
    """Keep the highest captured elevation within each raster cell."""
    height, width = shape
    west, north_edge = transform.c, transform.f
    east_edge, south = transform * (width, height)
    inside = valid & (east >= west) & (east < east_edge) & (north > south) & (north <= north_edge)
    cols = ((east[inside] - west) / transform.a).astype(np.intp).clip(0, width - 1)
    rows = ((north_edge - north[inside]) / -transform.e).astype(np.intp).clip(0, height - 1)
    output = np.full(shape, -np.inf)
    np.maximum.at(output, (rows, cols), elevation[inside])
    return output


def convert(args):
    depth, channel = read_depth(args.depth_exr, args.channel)
    east, north, z, valid = back_project(depth, args.capture_cm, args.fov_deg, args.max_depth_m)
    if not valid.any():
        raise ValueError("The EXR has no valid depth samples within the requested depth range.")

    cell = args.cell_size_m
    west, south, east_edge, north_edge = args.bounds_m or (
        math.ceil(np.nanmin(east) / cell) * cell,
        math.ceil(np.nanmin(north) / cell) * cell,
        math.floor(np.nanmax(east) / cell) * cell,
        math.floor(np.nanmax(north) / cell) * cell,
    )
    width, height = round((east_edge - west) / cell), round((north_edge - south) / cell)
    if not (math.isclose(east_edge - west, width * cell) and math.isclose(north_edge - south, height * cell)):
        raise ValueError("Both requested extents must be whole multiples of the cell size.")
    if min(width, height) < 20:
        raise ValueError("Rivelero experiments need at least 20 cells in each dimension.")
    if width * height > depth.size:
        raise ValueError("The grid has more cells than the capture has pixels. Check bounds and depth or increase cell size.")

    transform = from_origin(west, north_edge, cell, cell)
    if args.cell_max:
        surface = sample_cell_maxima(east, north, z, valid, transform, (height, width))
        resampling = "maximum captured elevation per cell"
    else:
        grid_east, grid_north = np.meshgrid(west + (np.arange(width) + 0.5) * cell,
                                           north_edge - (np.arange(height) + 0.5) * cell)
        surface = sample_surface(east, north, z, valid, grid_east, grid_north)
        resampling = "cell centre, interpolated from adjacent depth pixels"
    missing = np.count_nonzero(~np.isfinite(surface))
    if missing:
        locations = "cells" if args.cell_max else "centres"
        raise ValueError(f"{missing:,} of {surface.size:,} {locations} lack depth samples; no GeoTIFF written. "
                         "Choose bounds covered by the capture or recapture the missing area.")

    nw_east, nw_north = transform * (0.5, 0.5)
    nw_x, nw_y = nw_north * 100, nw_east * 100
    with rasterio.open(args.output, "w", driver="GTiff", width=width, height=height, count=1,
                       dtype="float32", crs=LOCAL_CRS,
                       transform=transform, compress="deflate") as dst:
        dst.write(surface.astype(np.float32), 1)
        dst.update_tags(source="Unreal perspective SceneDepth", depth_channel=channel, coordinate_mode="unreal_local",
                        capture_xyz_cm=",".join(map(str, args.capture_cm)), capture_horizontal_fov_deg=args.fov_deg,
                        unreal_northwest_x_cm=nw_x, unreal_northwest_y_cm=nw_y, unreal_datum_z_cm=0,
                        elevation_resampling=resampling)

    print(f"Wrote {args.output} ({width} × {height} at {cell:g} m, no missing cells).")
    print(f"Elevation {surface.min():.3f} to {surface.max():.3f} m.")
    print(f"Unreal bridge registration: northwest_cm=({nw_x:g}, {nw_y:g}), datum_z_cm=0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("depth_exr", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture-cm", type=float, nargs=3, default=(0, 0, 51000), metavar=("X", "Y", "Z"))
    parser.add_argument("--fov-deg", type=float, default=90)
    parser.add_argument("--channel")
    parser.add_argument("--cell-size-m", type=float, default=5)
    parser.add_argument("--cell-max", action="store_true",
                        help="Keep the maximum captured elevation in each cell for a surface with vegetation.")
    parser.add_argument("--bounds-m", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--max-depth-m", type=float, default=math.inf,
                        help="Exclude background pixels farther than this forward depth.")
    args = parser.parse_args()
    if not (0 < args.fov_deg < 180 and 0 < args.cell_size_m < math.inf and args.max_depth_m > 0):
        parser.error("Use a perspective FOV between 0 and 180, a finite positive cell size, and positive maximum depth.")
    if not all(map(math.isfinite, (*args.capture_cm, *(args.bounds_m or ())))):
        parser.error("Use finite capture coordinates and bounds.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        convert(args)
    except (ValueError, OSError, OverflowError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
