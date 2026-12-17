"""Operations on point sets."""
from scipy.spatial import KDTree
import geopandas as gpd
import numpy as np
import shapely


def thin_by_distance(pnts: gpd.GeoDataFrame, distance) -> gpd.GeoDataFrame:
    """Drop points until none is within ``distance`` of a kept point.

    The points are visited in row order. Each one that has not been
    dropped yet is kept, and every point within ``distance`` of it is
    dropped.

    Parameters
    ----------
    pnts : geopandas.GeoDataFrame
        Point geometries, in a projected CRS.
    distance : float
        Minimum distance between kept points, in CRS units.

    Returns
    -------
    geopandas.GeoDataFrame
        The kept rows of ``pnts``, in their original order.
    """
    coords = shapely.get_coordinates(pnts.geometry.to_numpy())
    tree = KDTree(coords)
    keep = np.zeros(len(coords), dtype=bool)
    dropped = np.zeros(len(coords), dtype=bool)
    # Neighbours are searched only for the kept points. Searching them for
    # every point at once would store about (distance / res)^2 neighbours
    # per point of a dense raster.
    for i in range(len(coords)):
        if dropped[i]:
            continue
        keep[i] = True
        dropped[tree.query_ball_point(coords[i], r=distance)] = True
    return pnts[keep].copy()
