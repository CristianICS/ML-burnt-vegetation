"""Summer Landsat scenes from Google Earth Engine, and their NDVI.

The scenes of one year are selected once, here, so that the sun position in
`illumination` and the NDVI composite always come from the same images:
every Landsat 5, 7 and 8 Collection 2 Tier 1 L2 scene of June and July.
"""
import ee
import numpy as np
from rasterio.transform import from_bounds

from .raster import RasterTile
from .services import TiledService
from .tiles import Grid

GEE_PROJECT = "s-correction"

# Red and near-infrared bands of each sensor. Renaming them to common names
# lets the three collections be merged and composited together.
LANDSAT = {
    "LANDSAT/LT05/C02/T1_L2": ("SR_B3", "SR_B4"),
    "LANDSAT/LE07/C02/T1_L2": ("SR_B3", "SR_B4"),
    "LANDSAT/LC08/C02/T1_L2": ("SR_B4", "SR_B5"),
}

# Collection 2 surface reflectance is stored as scaled integers. The offset
# does not cancel out in a normalized difference, so it must be applied.
SR_SCALE = 2.75e-05
SR_OFFSET = -0.2

# QA_PIXEL bits of dilated cloud, cirrus, cloud, cloud shadow and snow.
QA_MASK = 0b111110

# Earth Engine encodes requests as JSON, which has no NaN.
NODATA = -9999


def summer_scenes(year):
    """Select the June and July Landsat scenes of one year.

    Parameters
    ----------
    year : int or ee.Number
        Year of the scenes.

    Returns
    -------
    ee.ImageCollection
        Scenes of every sensor in `LANDSAT`, with the bands ``red``,
        ``nir`` and ``QA_PIXEL`` and all their properties.
    """
    start = ee.Date.fromYMD(year, 6, 1)
    end = start.advance(2, "month")
    scenes = None
    for name, (red, nir) in LANDSAT.items():
        sensor = (
            ee.ImageCollection(name)
            .filterDate(start, end)
            .select([red, nir, "QA_PIXEL"], ["red", "nir", "QA_PIXEL"])
        )
        scenes = sensor if scenes is None else scenes.merge(sensor)
    return scenes


def ndvi_composite(year):
    """Build the NDVI of the median June-July reflectance.

    The median is taken per band before the NDVI, as the old HarmoPAF
    composites did, and only over clear pixels.

    Parameters
    ----------
    year : int
        Year of the composite.

    Returns
    -------
    ee.Image
        Single float band ``NDVI``. `NODATA` where no scene has a clear
        pixel.
    """
    def reflectance(scene):
        clear = scene.select("QA_PIXEL").bitwiseAnd(QA_MASK).eq(0)
        return (
            scene.select(["red", "nir"])
            .multiply(SR_SCALE)
            .add(SR_OFFSET)
            .updateMask(clear)
        )

    median = summer_scenes(year).map(reflectance).median()
    return (
        median.normalizedDifference(["nir", "red"])
        .rename("NDVI")
        .toFloat()
        .unmask(NODATA)
    )


def add_ndvi(pnts, max_workers=4, project=GEE_PROJECT):
    """Add the summer NDVI of each point's year.

    Parameters
    ----------
    pnts : geopandas.GeoDataFrame
        Point geometries, in any CRS, with an integer ``year`` column.
    max_workers : int, default 4
        Number of tiles computed at the same time.
    project : str, default GEE_PROJECT
        Google Cloud project used to initialize Earth Engine.

    Returns
    -------
    geopandas.GeoDataFrame
        Copy of ``pnts``, in its own CRS and row order, with the column
        ``NDVI``. NaN where no scene of the year has a clear pixel.
    """
    years = pnts["year"].to_numpy()
    ndvi = np.full(len(pnts), np.nan)
    # One composite per year, so the points are sent to Earth Engine in
    # groups of the same year and put back by position.
    for year in np.unique(years):
        pos = np.flatnonzero(years == year)
        service = NDVIService(int(year), max_workers=max_workers,
                              project=project)
        ndvi[pos] = service.extract(pnts.iloc[pos])["NDVI"].to_numpy()
    return pnts.assign(NDVI=ndvi)


def sample_ndvi(pnts, year="year", batch=4000, project=GEE_PROJECT):
    """Sample the summer NDVI of each point's year, pixel by pixel.

    `add_ndvi` downloads the composite around the points, which suits dense
    points. This asks Earth Engine only for the pixels under the points, which
    suits points scattered over a large area and many years. Both read the
    same composite on the same grid.

    Parameters
    ----------
    pnts : geopandas.GeoDataFrame
        Point geometries, in any CRS.
    year : str, default "year"
        Integer column with the year of the composite of each point.
    batch : int, default 4000
        Points per request. Earth Engine returns at most 5000 features.
    project : str, default GEE_PROJECT
        Google Cloud project used to initialize Earth Engine.

    Returns
    -------
    numpy.ndarray
        NDVI of each point, in the row order of ``pnts``. NaN where no scene
        of the year has a clear pixel.
    """
    ee.Initialize(project=project)
    crs = f"EPSG:{NDVIService.crs}"
    pts = pnts.to_crs(NDVIService.crs)
    xs, ys = pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy()
    years = pnts[year].to_numpy()
    # The cell corners of `NDVIService.grid`, so that the pixels are the same.
    transform = [30, 0, 15, 0, -30, 15]
    ndvi = np.full(len(pnts), np.nan)
    for value in np.unique(years):
        image = ndvi_composite(int(value))
        positions = np.flatnonzero(years == value)
        for start in range(0, len(positions), batch):
            chunk = positions[start:start + batch]
            features = ee.FeatureCollection([
                ee.Feature(ee.Geometry.Point([xs[i], ys[i]], crs),
                           {"pos": int(i)})
                for i in chunk
            ])
            sampled = image.reduceRegions(
                features, ee.Reducer.first(), crs=crs, crsTransform=transform
            ).getInfo()["features"]
            for feature in sampled:
                props = feature["properties"]
                ndvi[props["pos"]] = props.get("first", np.nan)
    ndvi[ndvi == NODATA] = np.nan
    return ndvi


class NDVIService(TiledService):
    """Summer NDVI of one year, computed by Earth Engine on request.

    Parameters
    ----------
    year : int
        Year of the June-July composite.
    max_px : int, default 2000
        Maximum number of cells per tile side. ``computePixels`` refuses
        requests over 48 MiB, counting 5 bytes per cell (the value and its
        mask), so at most about 3170 px a side.
    max_workers : int, default 4
        Number of tiles computed at the same time.
    project : str, default GEE_PROJECT
        Google Cloud project used to initialize Earth Engine.
    """
    crs = 25830
    band_names = ("NDVI",)

    def __init__(self, year, max_px=2000, max_workers=4, project=GEE_PROJECT):
        super().__init__(res=30, max_px=max_px, max_workers=max_workers)
        self.year = year
        self.project = project

    def grid(self, session):
        """Initialize Earth Engine and return the Landsat pixel grid.

        Earth Engine resamples the scenes to whatever grid is requested.
        The scenes in UTM zone 30 have their cell corners at 15 m past a
        multiple of 30, so this grid keeps their pixels unchanged. Scenes
        in zone 31 are resampled in any case.
        """
        # Here rather than in __init__, so that building the service does
        # not need a connection, and before the worker threads start.
        ee.Initialize(project=self.project)
        return Grid(15.0, 15.0, self.res)

    def fetch(self, session, bounds, grid):
        """Compute the composite over ``bounds`` with ``computePixels``."""
        minx, miny, maxx, maxy = bounds
        width = round((maxx - minx) / grid.res)
        height = round((maxy - miny) / grid.res)
        request = {
            "expression": ndvi_composite(self.year),
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": width, "height": height},
                "affineTransform": {
                    "scaleX": grid.res,
                    "shearX": 0,
                    "translateX": minx,
                    "shearY": 0,
                    "scaleY": -grid.res,
                    "translateY": maxy,
                },
                "crsCode": f"EPSG:{self.crs}",
            },
        }
        try:
            pixels = ee.data.computePixels(request)
        except ee.EEException as exc:
            raise RuntimeError(f"computePixels failed: {exc}") from exc

        # The result is a structured array with one field per band.
        ndvi = pixels["NDVI"]
        if ndvi.shape != (height, width):
            raise RuntimeError(
                f"Requested {width} x {height} px, got"
                f" {ndvi.shape[1]} x {ndvi.shape[0]}."
            )
        return RasterTile(
            ndvi,
            from_bounds(*bounds, width, height),
            self.band_names,
            nodata=NODATA,
        )
