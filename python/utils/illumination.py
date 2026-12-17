r"""Local illumination of the terrain at the time of the Landsat scenes.

The illumination condition (IL) is the cosine of the angle between the sun
and the normal of the ground:

.. math::

    IL = \cos\theta_z \cos\beta
       + \sin\theta_z \sin\beta \cos(\varphi_s - \alpha)

where :math:`\theta_z` is the solar zenith, :math:`\varphi_s` the solar
azimuth, :math:`\beta` the slope and :math:`\alpha` the aspect.
"""
import ee
import numpy as np

from .landsat import GEE_PROJECT, summer_scenes
from .tiles import assign_points_to_tiles

SUN_PROPERTIES = ("SUN_AZIMUTH", "SUN_ELEVATION")


def illumination(slope, aspect, sun_azimuth, sun_elevation):
    """Cosine of the local solar incidence angle.

    Parameters
    ----------
    slope, aspect : array_like
        Terrain slope and aspect, in degrees. Aspect is clockwise from
        north, as GDAL and Landsat measure it.
    sun_azimuth, sun_elevation : array_like
        Sun position, in degrees.

    Returns
    -------
    array_like
        IL, from -1 (sun behind the slope) to 1 (sun normal to it).
        NaN where any input is NaN.
    """
    zenith = np.deg2rad(90 - sun_elevation)
    slope = np.deg2rad(slope)
    return (
        np.cos(zenith) * np.cos(slope)
        + np.sin(zenith) * np.sin(slope)
        * np.cos(np.deg2rad(sun_azimuth - aspect))
    )


def add_sun_geometry(pnts, area, project=GEE_PROJECT):
    """Add the mean sun position of the June-July Landsat scenes.

    Each point gets the mean over every Landsat 5, 7 and 8 scene that
    intersects its tile of ``area`` in June and July of its ``year``.
    Averaging over the tile instead of taking each point's own scene keeps
    the value constant within a tile, as the old composite-based code did.

    Parameters
    ----------
    pnts : geopandas.GeoDataFrame
        Point geometries with an integer ``year`` column.
    area : geopandas.GeoDataFrame or geopandas.GeoSeries
        Tiles that group the points, in any CRS.
    project : str, default GEE_PROJECT
        Google Cloud project used to initialize Earth Engine.

    Returns
    -------
    geopandas.GeoDataFrame
        Copy of ``pnts`` with the columns ``sun_azimuth`` and
        ``sun_elevation``, in degrees. NaN for points outside every tile
        and for tiles without scenes.
    """
    ee.Initialize(project=project)

    tiles = area.geometry.to_crs(pnts.crs)
    pnt_idx, tile_idx = assign_points_to_tiles(tiles, pnts)
    years = pnts["year"].to_numpy()[pnt_idx]

    # Only the tiles that hold points are sent, each once.
    used = np.unique(tile_idx)
    shapes = tiles.iloc[used].to_crs(4326)
    collection = ee.FeatureCollection([
        ee.Feature(ee.Geometry(shape.__geo_interface__), {"tile": int(t)})
        for t, shape in zip(used, shapes)
    ])
    # One request for every tile and year, instead of one per tile, sensor
    # and property.
    means = _mean_sun(collection, sorted(set(years.tolist()))).getInfo()
    lookup = {
        (f["properties"]["tile"], f["properties"]["year"]):
            f["properties"]["mean"]
        for f in means["features"]
    }

    sun = np.full((len(pnts), 2), np.nan)
    for (t, y), mean in lookup.items():
        # The mean of an empty collection is a list of nulls.
        if None in mean:
            continue
        sun[pnt_idx[(tile_idx == t) & (years == y)]] = mean
    return pnts.assign(sun_azimuth=sun[:, 0], sun_elevation=sun[:, 1])


def _mean_sun(tiles, years):
    """Build the Earth Engine query for the mean sun position.

    Parameters
    ----------
    tiles : ee.FeatureCollection
        One feature per tile, with a ``tile`` property.
    years : list of int
        Years to average over, each on its own.

    Returns
    -------
    ee.FeatureCollection
        One feature without geometry per tile and year, with the
        properties ``tile``, ``year`` and ``mean`` (azimuth, elevation).
    """
    def per_year(year):
        dated = summer_scenes(year)

        def per_tile(tile):
            mean = dated.filterBounds(tile.geometry()).reduceColumns(
                ee.Reducer.mean().repeat(len(SUN_PROPERTIES)),
                list(SUN_PROPERTIES),
            ).get("mean")
            return ee.Feature(
                None, {"tile": tile.get("tile"), "year": year, "mean": mean}
            )

        return tiles.map(per_tile)

    return ee.FeatureCollection([per_year(y) for y in years]).flatten()
