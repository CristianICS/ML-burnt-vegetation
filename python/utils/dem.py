"""Elevation, slope and aspect from the IGN (Spain) WCS DEM.

The DEM is requested on demand instead of being stored locally, so only the
areas that contain points are downloaded.
"""
from io import BytesIO
import math
import xml.etree.ElementTree as ET

from osgeo import gdal, gdal_array
import geopandas as gpd
import numpy as np
import rasterio
import requests

from .raster import RasterTile
from .services import TiledService
from .tiles import Grid

# Make GDAL raise Python exceptions instead of returning None. This also
# answers the FutureWarning: GDAL 4.0 will make exceptions the default.
gdal.UseExceptions()

GML_NS = {"gml": "http://www.opengis.net/gml/3.2"}


class DEMService(TiledService):
    """IGN 25 m DEM, with slope and aspect computed after download.

    Parameters
    ----------
    max_px : int, default 2000
        Maximum number of cells per tile side.
    max_workers : int, default 4
        Number of tiles downloaded at the same time.
    """
    url = "https://servicios.idee.es/wcs-inspire/mdt"
    coverage_id = "Elevacion25830_25"
    crs = 25830
    # Same order as the bands stacked in `_compute_products`.
    band_names = ("dem", "slope", "aspect")

    def __init__(self, max_px=2000, max_workers=4):
        super().__init__(max_px=max_px, max_workers=max_workers)

    def grid(self, session):
        """Read the coverage pixel grid from a DescribeCoverage request.

        Tiles must be snapped to this grid. Otherwise the server resamples
        every request and the values shift by up to half a cell.

        Raises
        ------
        RuntimeError
            If the request fails, or the grid is missing, rotated or has
            non-square pixels.
        """
        params = {
            "service": "WCS",
            "request": "DescribeCoverage",
            "version": "2.0.1",
            "coverageId": self.coverage_id,
        }
        try:
            response = session.get(self.url, params=params, timeout=60)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"DescribeCoverage failed: {exc}") from exc

        root = ET.fromstring(response.content)
        grid = root.find(".//gml:RectifiedGrid", GML_NS)
        if grid is None:
            raise RuntimeError(
                f"No RectifiedGrid for coverage {self.coverage_id!r}"
            )

        origin = grid.findtext(
            "gml:origin/gml:Point/gml:pos", namespaces=GML_NS
        )
        if origin is None:
            raise RuntimeError("RectifiedGrid has no origin.")
        ox, oy = map(float, origin.split())
        offsets = [
            tuple(map(float, (v.text or "").split()))
            for v in grid.findall("gml:offsetVector", GML_NS)
        ]
        (dx, rot_x), (rot_y, dy) = offsets
        # The tiling assumes a north-up grid with square cells.
        if rot_x or rot_y:
            raise RuntimeError("Rotated coverage grids are not supported.")
        if not math.isclose(abs(dx), abs(dy)):
            raise RuntimeError(f"Non-square pixels: {dx} x {dy}")

        # GML places the origin at the centre of the first cell, not its
        # corner.
        return Grid(x0=ox - dx / 2, y0=oy - dy / 2, res=abs(dx))

    def fetch(self, session, bounds, grid):
        """Download the DEM over ``bounds`` and add slope and aspect."""
        # Slope and aspect need a 3x3 window. The buffer gives the cells on
        # the tile border their real neighbours instead of extrapolated edges.
        pad = 2 * grid.res
        minx, miny, maxx, maxy = bounds
        bounds = (minx - pad, miny - pad, maxx + pad, maxy + pad)

        dem, meta = self._download(session, bounds)
        _check_alignment(bounds, meta["transform"], grid.res)
        products = _compute_products(dem, meta)
        return RasterTile(products, meta["transform"], self.band_names)

    def _download(self, session, bounds):
        """Request the DEM within ``bounds`` with a WCS GetCoverage.

        Returns
        -------
        dem : numpy.ndarray
            Elevation values, shape (rows, cols).
        meta : dict
            Rasterio metadata of the downloaded raster.
        """
        minx, miny, maxx, maxy = bounds

        # Passing params instead of formatting the URL lets requests handle
        # the encoding of the parentheses and commas in the subsets.
        params = {
            "service": "WCS",
            "request": "GetCoverage",
            "version": "2.0.1",
            "coverageId": self.coverage_id,
            # A list is the only way to make requests send 'subset' twice.
            "subset": [f"x({minx},{maxx})", f"y({miny},{maxy})"],
            "format": "image/tiff",
        }
        try:
            response = session.get(self.url, params=params, timeout=60)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"WCS request failed: {exc}") from exc

        with rasterio.MemoryFile(BytesIO(response.content)) as memfile:
            with memfile.open() as ds:
                return ds.read(1), ds.meta.copy()


def _check_alignment(bounds, transform, res):
    """Fail if the server returned a raster off the requested pixel grid.

    A misaligned raster would not fail anywhere else: it would silently
    shift every sampled value. Checking here turns that into an error.

    Parameters
    ----------
    bounds : tuple of float
        ``(xmin, ymin, xmax, ymax)`` that was requested.
    transform : affine.Affine
        Transform of the returned raster.
    res : float
        Expected cell size.

    Raises
    ------
    RuntimeError
        If the origin or the cell size differ from the requested ones.
    """
    minx, _, _, maxy = bounds
    ok = (
        math.isclose(transform.a, res)
        and math.isclose(transform.e, -res)
        and math.isclose(transform.c, minx, abs_tol=1e-6)
        and math.isclose(transform.f, maxy, abs_tol=1e-6)
    )
    if not ok:
        raise RuntimeError(
            f"Returned raster is misaligned: requested origin ({minx}, {maxy})"
            f" at {res} m, got ({transform.c}, {transform.f}) at"
            f" ({transform.a}, {transform.e})."
        )


def _compute_products(dem, meta):
    """Compute slope and aspect, stacked with the elevation.

    Parameters
    ----------
    dem : numpy.ndarray
        Elevation values, shape (rows, cols).
    meta : dict
        Rasterio metadata of ``dem``.

    Returns
    -------
    numpy.ndarray
        Elevation, slope (degrees) and aspect (degrees), shape
        (rows, cols, 3). Invalid cells are NaN.

    Notes
    -----
    `gdal.DEMProcessing` only accepts a `gdal.Dataset`, so the array is
    wrapped in an in-memory dataset with its georeferencing.
    """
    nodata = meta.get("nodata")

    # NaN propagates through the slope window, so cells next to nodata are
    # also marked invalid instead of using the nodata value as elevation.
    invalid = ~np.isfinite(dem)
    if nodata is not None and not np.isnan(nodata):
        invalid |= dem == nodata

    arr = dem.astype(np.float32)
    arr[invalid] = np.nan

    src = gdal_array.OpenArray(arr)
    # Slope depends on the cell size, which GDAL reads from the transform.
    src.SetGeoTransform(meta["transform"].to_gdal())
    if meta.get("crs"):
        src.SetProjection(meta["crs"].to_wkt())
    src.GetRasterBand(1).SetNoDataValue(np.nan)

    slope = gdal.DEMProcessing(
        "", src, "slope", format="MEM", computeEdges=True
    )
    aspect = gdal.DEMProcessing(
        "",
        src,
        "aspect",
        format="MEM",
        computeEdges=True,
        # Flat cells have no aspect. 0 keeps them numeric for the models.
        zeroForFlat=True,
    )

    def read_band(ds):
        band = ds.GetRasterBand(1)
        out = band.ReadAsArray()
        # Each band gets its own copy of the mask so one band's invalid
        # cells don't leak into the other.
        mask = invalid | ~np.isfinite(out)
        # Add any cells that GDAL itself couldn't compute.
        gdal_nodata = band.GetNoDataValue()
        if gdal_nodata is not None and not np.isnan(gdal_nodata):
            mask |= out == gdal_nodata
        out[mask] = np.nan
        return out

    return np.stack([arr, read_band(slope), read_band(aspect)], axis=2)


def extract_dem_values(pnts: gpd.GeoDataFrame, max_workers=4):
    """Add elevation, slope and aspect at each point.

    Kept for the scripts that predate `DEMService`.

    Parameters
    ----------
    pnts : geopandas.GeoDataFrame
        Point geometries, in any CRS.
    max_workers : int, default 4
        Number of tiles downloaded at the same time.

    Returns
    -------
    geopandas.GeoDataFrame
        Copy of ``pnts`` in EPSG:25830 with the columns ``dem``, ``slope``
        and ``aspect``, in the original row order.
    """
    return DEMService(max_workers=max_workers).extract(pnts)
