"""Extract elevation, slope and aspect at point locations from a WCS DEM.

The DEM is requested on demand from the IGN (Spain) WCS service instead of
being stored locally, so only the tiles that contain points are downloaded.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import NamedTuple
import math
import xml.etree.ElementTree as ET

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from shapely import box
from osgeo import gdal, gdal_array
from rasterio.transform import rowcol
import numpy as np
import rasterio
import geopandas as gpd

WCS_URL = "https://servicios.idee.es/wcs-inspire/mdt"
COVERAGE_ID = "Elevacion25830_25"
COVERAGE_EPSG = 25830

GML_NS = {"gml": "http://www.opengis.net/gml/3.2"}

# Same order as the bands stacked in `_compute_products`.
BAND_NAMES = ("dem", "slope", "aspect")


class CoverageGrid(NamedTuple):
    """Pixel grid of a WCS coverage.

    Attributes
    ----------
    x0, y0 : float
        Coordinates of the top-left cell corner, in the coverage CRS.
    res : float
        Cell size in the coverage CRS units.
    """
    x0: float
    y0: float
    res: float


def _make_session(pool_size=4):
    """Create an HTTP session that retries transient WCS failures.

    A single failed request would otherwise abort the whole extraction,
    since all tiles are processed in the same call.

    Parameters
    ----------
    pool_size : int, default 4
        Maximum number of open connections. It should match the number of
        worker threads, or the threads would wait for a free connection.

    Returns
    -------
    requests.Session
        Session that retries connection errors and 429/5xx responses with
        exponential backoff (1, 2, 4, 8, 16 s).
    """
    retry = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        # Let the server decide how long to wait when it is overloaded.
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=pool_size,
        pool_maxsize=pool_size,
    )
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _coverage_grid(session, coverage_id=COVERAGE_ID):
    """Read the coverage pixel grid from a WCS DescribeCoverage request.

    Tiles must be snapped to this grid. Otherwise the server resamples
    every request and the values shift by up to half a cell.

    Parameters
    ----------
    session : requests.Session
        Session used for the request.
    coverage_id : str, default COVERAGE_ID
        Identifier of the coverage in the WCS.

    Returns
    -------
    CoverageGrid
        Top-left cell corner and resolution of the coverage.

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
        "coverageId": coverage_id,
    }
    try:
        response = session.get(WCS_URL, params=params, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"DescribeCoverage failed: {exc}") from exc

    root = ET.fromstring(response.content)
    grid = root.find(".//gml:RectifiedGrid", GML_NS)
    if grid is None:
        raise RuntimeError(
            f"No RectifiedGrid in DescribeCoverage for {coverage_id!r}"
        )

    origin = grid.findtext("gml:origin/gml:Point/gml:pos", namespaces=GML_NS)
    if origin is None:
        raise RuntimeError("RectifiedGrid has no origin.")
    ox, oy = map(float, origin.split())
    offsets = [
        tuple(map(float, (v.text or "").split()))
        for v in grid.findall("gml:offsetVector", GML_NS)
    ]
    (dx, rot_x), (rot_y, dy) = offsets
    # The tiling below assumes a north-up grid with square cells.
    if rot_x or rot_y:
        raise RuntimeError("Rotated coverage grids are not supported.")
    if not math.isclose(abs(dx), abs(dy)):
        raise RuntimeError(f"Non-square pixels: {dx} x {dy}")

    # GML places the origin at the centre of the first cell, not its corner.
    return CoverageGrid(x0=ox - dx / 2, y0=oy - dy / 2, res=abs(dx))


def _split_bbox(
    xmin, ymin, xmax, ymax,
    res: float = 25.0,
    max_px: int = 2000,
    x0: float = 0.0,
    y0: float = 0.0,
):
    """Split a bounding box into grid-aligned tiles without gaps or overlap.

    The WCS limits the size of a single request, so large extents must be
    downloaded in pieces. Snapping the tiles to the coverage grid keeps the
    downloaded cells identical to the original ones.

    Parameters
    ----------
    xmin, ymin, xmax, ymax : float
        Extent to cover, in a projected CRS.
    res : float, default 25.0
        Cell size of the coverage, in CRS units.
    max_px : int, default 2000
        Maximum number of cells per tile side.
    x0, y0 : float, default 0.0
        Any cell corner of the coverage (see `_coverage_grid`).

    Returns
    -------
    list of shapely.Polygon
        Tiles covering the extent, the ones on the right and top edges
        possibly smaller than ``max_px``.
    """
    xmin = x0 + math.floor((xmin - x0) / res) * res
    ymin = y0 + math.floor((ymin - y0) / res) * res
    xmax = x0 + math.ceil((xmax - x0) / res) * res
    ymax = y0 + math.ceil((ymax - y0) / res) * res

    step = res * max_px
    tiles = []
    y = ymin
    while y < ymax:
        x = xmin
        while x < xmax:
            bounds = (x, y, min(x + step, xmax), min(y + step, ymax))
            tiles.append(box(*bounds))
            x += step
        y += step
    return tiles


def _download_dem(session, out_box):
    """Download the DEM within a bounding box.

    Parameters
    ----------
    session : requests.Session
        Session with retries, shared between worker threads.
    out_box : shapely.Polygon
        Region to download, in the coverage CRS.

    Returns
    -------
    dem : numpy.ndarray
        Elevation values, shape (rows, cols).
    dem_meta : dict
        Rasterio metadata of the downloaded raster.

    Raises
    ------
    RuntimeError
        If the request fails after all retries.
    """
    minx, miny, maxx, maxy = out_box.bounds

    # Passing params instead of formatting the URL lets requests handle
    # the encoding of the parentheses and commas in the subsets.
    params = {
        "service": "WCS",
        "request": "GetCoverage",
        "version": "2.0.1",
        "coverageId": COVERAGE_ID,
        # A list is the only way to make requests send 'subset' twice.
        "subset": [f"x({minx},{maxx})", f"y({miny},{maxy})"],
        "format": "image/tiff",
    }

    try:
        response = session.get(WCS_URL, params=params, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"WCS request failed: {exc}") from exc

    # Reading from memory avoids writing and cleaning up temporary files.
    with rasterio.MemoryFile(BytesIO(response.content)) as memfile:
        with memfile.open() as ds:  # type: ignore[assignment]
            dem = ds.read(1)
            dem_meta = ds.meta.copy()

    return dem, dem_meta


def _check_alignment(out_box, transform, res):
    """Fail if the server returned a raster off the requested pixel grid.

    A misaligned raster would not fail anywhere else: it would silently
    shift every sampled value. Checking here turns that into an error.

    Parameters
    ----------
    out_box : shapely.Polygon
        Region that was requested.
    transform : affine.Affine
        Transform of the returned raster.
    res : float
        Expected cell size.

    Raises
    ------
    RuntimeError
        If the origin or the cell size differ from the requested ones.
    """
    minx, _, _, maxy = out_box.bounds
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


def _process_tile(session, tile_geom, xs, ys, res):
    """Download one tile and sample its DEM products at the given points.

    This is the unit of work run by each thread, so it returns only the
    small array of sampled values and lets the tile raster be freed.

    Parameters
    ----------
    session : requests.Session
        Session with retries, shared between worker threads.
    tile_geom : shapely.Polygon
        Tile to download, aligned to the coverage grid.
    xs, ys : numpy.ndarray
        Coordinates of the points inside the tile.
    res : float
        Cell size of the coverage.

    Returns
    -------
    numpy.ndarray
        Values sampled at each point, shape (len(xs), 3).
    """
    # Slope and aspect need a 3x3 window. The buffer gives the cells on the
    # tile border their real neighbours instead of extrapolated edges.
    out_box = tile_geom.buffer(2 * res, join_style="mitre")
    dem, meta = _download_dem(session, out_box)
    _check_alignment(out_box, meta["transform"], res)
    products = _compute_products(dem, meta)
    return _sample(xs, ys, products, meta["transform"], meta["nodata"])


def _compute_products(dem: np.ndarray, meta: dict) -> np.ndarray:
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
        (rows, cols, 3).

    Notes
    -----
    `gdal.DEMProcessing` only accepts a `gdal.Dataset`, so the array is
    wrapped in an in-memory dataset with its georeferencing.
    """
    src_nodata = meta.get("nodata")

    # NaN propagates through the slope window, so cells next to nodata are
    # also marked invalid instead of using the nodata value as elevation.
    invalid = ~np.isfinite(dem)
    if src_nodata is not None and not np.isnan(src_nodata):
        invalid |= dem == src_nodata

    arr = dem.astype(np.float32)
    arr[invalid] = np.nan

    src = gdal_array.OpenArray(arr)
    # Slope depends on the cell size, which GDAL reads from the transform.
    src.SetGeoTransform(meta["transform"].to_gdal())
    if meta.get("crs"):
        src.SetProjection(meta["crs"].to_wkt())
    src.GetRasterBand(1).SetNoDataValue(np.nan)

    slope = gdal.DEMProcessing(
        "",
        src,
        "slope",
        format="MEM",
        computeEdges=True
    )

    aspect = gdal.DEMProcessing(
        "",
        src,
        "aspect",
        format="MEM",
        computeEdges=True,
        # Flat cells have no aspect. 0 keeps them numeric for the models.
        zeroForFlat=True
    )

    def open_band(src, invalid):
        band = src.GetRasterBand(1)
        arr = band.ReadAsArray()
        arr_nodata = band.GetNoDataValue()

        # Add any cells that GDAL itself couldn't compute.
        if arr_nodata is not None and not np.isnan(arr_nodata):
            invalid |= arr == arr_nodata
        invalid |= ~np.isfinite(arr)

        arr[invalid] = np.nan if src_nodata is None else src_nodata
        return arr

    # Each band gets its own copy so one band's invalid cells don't leak
    # into the other.
    slope_arr = open_band(slope, invalid.copy())
    aspect_arr = open_band(aspect, invalid.copy())
    return np.stack([arr, slope_arr, aspect_arr], axis=2)


def _sample(
    xs,
    ys,
    products,
    transform,
    nodata=None,
    names=BAND_NAMES
):
    """Sample a raster at point coordinates.

    Parameters
    ----------
    xs, ys : numpy.ndarray
        Point coordinates, in the raster CRS.
    products : numpy.ndarray
        Raster values, shape (rows, cols) or (rows, cols, bands).
    transform : affine.Affine
        Transform of ``products``.
    nodata : float, optional
        Value converted to NaN in the output.
    names : sequence of str, default NAMES
        Band names. Only used to check the number of bands.

    Returns
    -------
    numpy.ndarray
        Sampled values, shape (len(xs), bands). Points outside the raster
        or on nodata cells are NaN.

    Raises
    ------
    ValueError
        If the number of names and bands differ.
    """
    arr = products if products.ndim == 3 else products[..., np.newaxis]

    height, width, n_bands = arr.shape
    if len(names) != n_bands:
        raise ValueError(f"Expected {n_bands} names, got {len(names)}")

    rows, cols = rowcol(transform, xs, ys)
    rows, cols = np.asarray(rows), np.asarray(cols)

    # Out-of-range indices would wrap around (negative) or raise, so those
    # points are left as NaN instead.
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)

    sampled = arr[rows[inside], cols[inside]]
    block = sampled.astype(np.float64)
    if nodata is not None and not np.isnan(nodata):
        block[sampled == nodata] = np.nan

    values = np.full((len(xs), n_bands), np.nan)
    values[inside] = block

    return values


def extract_dem_values(pnts: gpd.GeoDataFrame, max_workers=4):
    """Add elevation, slope and aspect at each point.

    Parameters
    ----------
    pnts : geopandas.GeoDataFrame
        Point geometries, in any CRS.
    max_workers : int, default 4
        Number of tiles downloaded at the same time. Kept low to avoid
        overloading the public WCS.

    Returns
    -------
    geopandas.GeoDataFrame
        Copy of ``pnts`` in the coverage CRS with the columns ``dem``,
        ``slope`` and ``aspect``, in the original row order.
    """
    pnts = pnts.to_crs(COVERAGE_EPSG)

    session = _make_session(pool_size=max_workers)
    grid = _coverage_grid(session)

    tiles = gpd.GeoSeries(
        _split_bbox(
            *pnts.total_bounds, res=grid.res, x0=grid.x0, y0=grid.y0
        ),
        crs=COVERAGE_EPSG
    )

    # Only tiles that contain points are downloaded. A point → tile mapping
    # (instead of a set of tiles) also tells which points to sample in each.
    pnt_idx, tile_idx = tiles.sindex.query(
        pnts.geometry,
        predicate="intersects"
    )
    # A point sitting exactly on a shared tile edge matches two tiles.
    # Keep only its first match so no point is sampled twice.
    pnt_idx, first = np.unique(pnt_idx, return_index=True)
    tile_idx = tile_idx[first]

    xs, ys = pnts.geometry.x.to_numpy(), pnts.geometry.y.to_numpy()
    # Filled by position, so the output keeps the row order of `pnts`
    # whatever order the tiles finish in.
    values = np.full((len(pnts), len(BAND_NAMES)), np.nan)

    # Threads, not processes: most of the time is spent waiting for the
    # server, and the GIL is released during network I/O and inside GDAL.
    # Leaving the block waits for all tiles, then closes the session.
    with session, ThreadPoolExecutor(max_workers) as ex:
        # Tiles finish in any order, so each future remembers the positions
        # of its points to know where its results go.
        futures = {}
        for t in np.unique(tile_idx):
            pos = pnt_idx[tile_idx == t]
            fut = ex.submit(
                _process_tile,
                session,
                tiles.iloc[t],
                xs[pos],
                ys[pos],
                grid.res
            )
            futures[fut] = pos
        # Writing results as they arrive frees each tile's memory early.
        # result() re-raises any error from the thread here.
        for fut in as_completed(futures):
            values[futures[fut]] = fut.result()

    return pnts.assign(**dict(zip(BAND_NAMES, values.T)))


if __name__ == "__main__":
    root = Path.cwd()
    print(root)
    labels = gpd.read_file(
        root / "data" / "labels" / "labels.gpkg",
        layer="manually_digitized"
    ).to_crs(25830)
    extracted_values = extract_dem_values(labels)

    print(extracted_values.shape[0] == labels.shape[0])
    print(extracted_values.head())
    extracted_values.info()
