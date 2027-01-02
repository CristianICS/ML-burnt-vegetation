"""Bare-ground labels from SIOSE, kept where the terrain is well lit and
the summer NDVI is that of bare soil.

Each SIOSE edition is processed on its own: its bare-soil pixels become
points, the points get the terrain, the sun position and the NDVI of their
year, and the badly lit or vegetated ones are dropped before thinning. The
output has one row per point and year.

The reflectance is extracted by ``point_id``, so an existing layer is never
overwritten: a new version needs another name in ``OUTPUT_LAYER``.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from utils import (
    YEARS,
    DEMService,
    SioseService,
    add_ndvi,
    add_sun_geometry,
    illumination,
    thin_by_distance,
)

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "labels" / "labels.gpkg"
# Bare-soil points checked by hand on PNOA 2018, with their summer NDVI.
MANUAL_LAYER = "bare_ground_manually"
OUTPUT_LAYER = "bare_ground_siose"

# Below this illumination, shading darkens the spectra of bare soil.
MIN_IL = 0.7
# Percentage of the manually checked points whose NDVI the range covers,
# centred on the median. Below 100 the extreme points don't set the bounds.
NDVI_COVERAGE = 90
# Minimum distance between labels, in metres, so that neighbouring labels
# are not near copies of each other.
THIN_DISTANCE = 200
SIOSE_RES = 10


def manual_ndvi_range(
    coverage=NDVI_COVERAGE,
    labels=LABELS,
    layer=MANUAL_LAYER
):
    """Return the NDVI range of the manually checked bare-soil points.

    Their own range covers every kind of bare soil in the area, from sandstone
    to limestone.

    Parameters
    ----------
    coverage : float, default NDVI_COVERAGE
        Percentage of the points inside the range, between 0 and 100. The
        rest is left out in equal parts below and above it; 100 gives the
        lowest and highest NDVI.

    Returns
    -------
    tuple of float
        Percentiles ``(100 - coverage) / 2`` and ``(100 + coverage) / 2``
        of ``NDVI``. Points without NDVI are ignored.
    """
    if not 0 < coverage <= 100:
        raise ValueError(f"coverage must be in (0, 100], got {coverage}.")
    ndvi = gpd.read_file(labels, layer=layer)["NDVI"].dropna()
    tail = (100 - coverage) / 2
    low, high = np.percentile(ndvi, [tail, 100 - tail])
    return float(low), float(high)


def bare_ground(area, ndvi_range, years=YEARS):
    """Find well-lit bare-soil points in every SIOSE edition.

    Parameters
    ----------
    area : geopandas.GeoDataFrame
        Tiles to cover, in any CRS. They also group the points for the sun
        position.
    ndvi_range : tuple of float
        Lowest and highest summer NDVI kept, both included. SIOSE polygons
        are generalized and can include vegetated pixels, which this drops.
    years : iterable of int, default YEARS
        SIOSE editions to process.

    Returns
    -------
    geopandas.GeoDataFrame
        Columns ``point_id``, ``year``, ``codiige``, ``dem``, ``slope``,
        ``aspect``, ``sun_azimuth``, ``sun_elevation``, ``IL`` and ``NDVI``,
        in EPSG:25830.
    """
    dem = DEMService()

    per_year = []
    for year in years:
        pts = SioseService(year=year, res=SIOSE_RES).scan(area)
        pts = pts.assign(year=year)
        pts = dem.extract(pts)
        pts = add_sun_geometry(pts, area)
        pts["IL"] = illumination(
            pts["slope"], pts["aspect"],
            pts["sun_azimuth"], pts["sun_elevation"],
        )
        # Filtering before thinning lets thinning choose among the valid
        # points only; otherwise a cluster whose first point is badly lit or
        # vegetated is lost entirely. Points without data (NaN) go too.
        pts = pts[pts["IL"] > MIN_IL]
        # After the IL filter, so that fewer points are sent to Earth Engine.
        pts = add_ndvi(pts)
        pts = pts[pts["NDVI"].between(*ndvi_range)]
        per_year.append(thin_by_distance(pts, distance=THIN_DISTANCE))
        print(f"{year}: {len(per_year[-1])} points")

    pts = pd.concat(per_year, ignore_index=True)
    pts["point_id"] = np.arange(1, len(pts) + 1)
    columns = [
        "point_id", "year", "codiige", "dem", "slope", "aspect",
        "sun_azimuth", "sun_elevation", "IL", "NDVI",
    ]
    return gpd.GeoDataFrame(pts[columns], geometry=pts.geometry, crs=pts.crs)


if __name__ == "__main__":
    # Checked first, because the extraction takes long.
    if OUTPUT_LAYER in gpd.list_layers(LABELS)["name"].to_numpy():
        raise SystemExit(
            f"{OUTPUT_LAYER} already exists in {LABELS.name}, and new points "
            "would change its point_id. Set another OUTPUT_LAYER."
        )
    area = gpd.read_file(ROOT / "data" / "tiles.geojson")
    ndvi_range = manual_ndvi_range()
    print(f"NDVI range: {ndvi_range[0]:.3f} to {ndvi_range[1]:.3f}")
    pts = bare_ground(area, ndvi_range)
    pts.to_file(LABELS, layer=OUTPUT_LAYER)
