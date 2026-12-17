"""Split an area into grid-aligned tiles and group points by tile."""
import math
from typing import NamedTuple

from shapely import box
import geopandas as gpd
import numpy as np


class Grid(NamedTuple):
    """Pixel grid of a raster service.

    Attributes
    ----------
    x0, y0 : float
        Coordinates of any cell corner, in the service CRS.
    res : float
        Cell size in the service CRS units.
    """
    x0: float
    y0: float
    res: float

    def snap(self, bounds):
        """Expand a bounding box outward to the nearest cell edges.

        Parameters
        ----------
        bounds : tuple of float
            ``(xmin, ymin, xmax, ymax)`` in the grid CRS.

        Returns
        -------
        tuple of float
            The smallest grid-aligned box that contains ``bounds``.
        """
        xmin, ymin, xmax, ymax = bounds
        x0, y0, res = self
        return (
            x0 + math.floor((xmin - x0) / res) * res,
            y0 + math.floor((ymin - y0) / res) * res,
            x0 + math.ceil((xmax - x0) / res) * res,
            y0 + math.ceil((ymax - y0) / res) * res,
        )


def split_bbox(bounds, grid, max_px=2000):
    """Split a bounding box into grid-aligned tiles without gaps or overlap.

    Services limit the size of a single request, so large extents must be
    downloaded in pieces. Snapping the tiles to the service grid keeps the
    downloaded cells identical to the original ones.

    Parameters
    ----------
    bounds : tuple of float
        ``(xmin, ymin, xmax, ymax)`` to cover, in a projected CRS.
    grid : Grid
        Pixel grid the tiles are aligned to.
    max_px : int, default 2000
        Maximum number of cells per tile side.

    Returns
    -------
    list of shapely.Polygon
        Tiles covering the extent, the ones on the right and top edges
        possibly smaller than ``max_px``.
    """
    xmin, ymin, xmax, ymax = grid.snap(bounds)

    step = grid.res * max_px
    tiles = []
    y = ymin
    while y < ymax:
        x = xmin
        while x < xmax:
            tiles.append(box(x, y, min(x + step, xmax), min(y + step, ymax)))
            x += step
        y += step
    return tiles


def create_tiles(area, crs, grid, max_px=2000):
    """Cover an area with grid-aligned tiles.

    Parameters
    ----------
    area : geopandas.GeoDataFrame, geopandas.GeoSeries or tuple of float
        Geometries to cover, in any CRS, or ``(xmin, ymin, xmax, ymax)``
        already in ``crs``.
    crs : int
        EPSG code of the tiles.
    grid : Grid
        Pixel grid the tiles are aligned to.
    max_px : int, default 2000
        Maximum number of cells per tile side.

    Returns
    -------
    geopandas.GeoSeries
        Tiles covering the bounding box of ``area``.
    """
    if isinstance(area, (gpd.GeoDataFrame, gpd.GeoSeries)):
        area = area.to_crs(crs).total_bounds
    return gpd.GeoSeries(split_bbox(area, grid, max_px), crs=crs)


def assign_points_to_tiles(tiles, pnts):
    """Match every point with the tile that contains it.

    Parameters
    ----------
    tiles : geopandas.GeoSeries
        Tiles, in the same CRS as ``pnts``.
    pnts : geopandas.GeoDataFrame
        Point geometries.

    Returns
    -------
    pnt_idx, tile_idx : numpy.ndarray
        Positions in ``pnts`` and in ``tiles`` of each match. Points outside
        every tile are left out.
    """
    pnt_idx, tile_idx = tiles.sindex.query(
        pnts.geometry,
        predicate="intersects"
    )
    # A point sitting exactly on a shared tile edge matches two tiles.
    # Keep only its first match so no point is sampled twice.
    pnt_idx, first = np.unique(pnt_idx, return_index=True)
    return pnt_idx, tile_idx[first]
