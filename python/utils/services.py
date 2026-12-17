"""Engine shared by every raster web service that is downloaded by tiles."""
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed

from rasterio.features import geometry_mask
from shapely import box
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .http import make_session
from .raster import RasterTile
from .tiles import Grid, assign_points_to_tiles, create_tiles


class TiledService(ABC):
    """Raster web service read in grid-aligned tiles, several at a time.

    A subclass sets ``crs`` and ``band_names`` and writes `fetch`. Services
    with a fixed pixel grid (a WCS) also override `grid`. Both `extract`
    (values at given points) and `scan` (points at every valid cell) are
    built on `fetch`.

    Parameters
    ----------
    res : float, optional
        Cell size to request, in ``crs`` units. Not needed when `grid`
        reads it from the server.
    max_px : int, default 2000
        Maximum number of cells per tile side accepted by the server.
    max_workers : int, default 4
        Number of tiles downloaded at the same time. Kept low to avoid
        overloading public services.
    """
    crs: int
    band_names: tuple[str, ...]

    def __init__(self, res=None, max_px=2000, max_workers=4):
        self.res = res
        self.max_px = max_px
        self.max_workers = max_workers

    def grid(self, session) -> Grid:
        """Return the pixel grid the tiles are aligned to.

        Services that render on request (a WMS) accept any grid, so the
        default one only fixes the cell size.
        """
        if self.res is None:
            raise ValueError(f"{type(self).__name__} needs a resolution.")
        return Grid(0.0, 0.0, self.res)

    @abstractmethod
    def fetch(self, session, bounds, grid) -> RasterTile:
        """Download one tile.

        Parameters
        ----------
        session : requests.Session
            Session with retries, shared between worker threads.
        bounds : tuple of float
            ``(xmin, ymin, xmax, ymax)`` aligned to ``grid``, in ``crs``.
        grid : Grid
            Pixel grid returned by `grid`.

        Returns
        -------
        RasterTile
            Raster covering at least ``bounds``, with ``band_names``.
        """

    def extract(self, pnts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Add the service bands as columns at each point.

        Parameters
        ----------
        pnts : geopandas.GeoDataFrame
            Point geometries, in any CRS.

        Returns
        -------
        geopandas.GeoDataFrame
            Copy of ``pnts`` in ``crs`` with one column per band, in the
            original row order. Points without data are NaN.
        """
        pnts = pnts.to_crs(self.crs)
        xs = pnts.geometry.x.to_numpy()
        ys = pnts.geometry.y.to_numpy()

        # Filled by position, so the output keeps the row order of `pnts`
        # whatever order the tiles finish in.
        values = np.full((len(pnts), len(self.band_names)), np.nan)

        with make_session(self.max_workers) as session:
            grid = self.grid(session)
            tiles = create_tiles(pnts, self.crs, grid, self.max_px)
            pnt_idx, tile_idx = assign_points_to_tiles(tiles, pnts)

            jobs = []
            for t in np.unique(tile_idx):
                pos = pnt_idx[tile_idx == t]
                x, y = xs[pos], ys[pos]
                # The tile only groups the points. Requesting just the box
                # around them avoids downloading empty parts of the tile.
                # The half-cell margin keeps a point that lies on a cell
                # edge inside the box.
                margin = grid.res / 2
                bounds = grid.snap((
                    x.min() - margin, y.min() - margin,
                    x.max() + margin, y.max() + margin,
                ))
                jobs.append((pos, bounds, _sampler(x, y)))

            for pos, sampled in self._run(session, grid, jobs):
                values[pos] = sampled

        return pnts.assign(**dict(zip(self.band_names, values.T)))

    def scan(self, area) -> gpd.GeoDataFrame:
        """Turn every valid cell inside an area into a point.

        Parameters
        ----------
        area : geopandas.GeoDataFrame, geopandas.GeoSeries or tuple of float
            Geometries to cover, in any CRS, or ``(xmin, ymin, xmax, ymax)``
            already in ``crs``.

        Returns
        -------
        geopandas.GeoDataFrame
            One point per cell centre that lies inside ``area`` and holds
            data in every band, with one column per band, in ``crs``. The
            order is the same on every run.
        """
        if isinstance(area, (gpd.GeoDataFrame, gpd.GeoSeries)):
            shape = area.to_crs(self.crs).union_all()
        else:
            shape = box(*area)
        shapely.prepare(shape)

        with make_session(self.max_workers) as session:
            grid = self.grid(session)
            tiles = create_tiles(shape.bounds, self.crs, grid, self.max_px)

            jobs = []
            for key, tile in enumerate(tiles):
                # The bounding box of an irregular area is mostly empty, so
                # tiles outside it are skipped and the others are cut to it.
                clip = _polygons(shape.intersection(tile))
                if clip.is_empty:
                    continue
                bounds = grid.snap(clip.bounds)
                jobs.append((key, bounds, _cell_finder(clip, self.crs)))

            # Thinning keeps the first point of each cluster, so the tiles
            # are joined in a fixed order rather than in completion order.
            parts = dict(self._run(session, grid, jobs))

        if not parts:
            return gpd.GeoDataFrame(
                {name: [] for name in self.band_names},
                geometry=[], crs=self.crs,
            )
        return pd.concat(
            [parts[key] for key in sorted(parts)], ignore_index=True
        )

    def _run(self, session, grid, jobs):
        """Fetch and process tiles in worker threads.

        Parameters
        ----------
        session : requests.Session
            Session shared between the threads.
        grid : Grid
            Pixel grid passed to `fetch`.
        jobs : list of tuple
            ``(key, bounds, process)`` for each tile. ``process`` turns the
            downloaded `RasterTile` into the result to keep.

        Yields
        ------
        key, result
            The job key and ``process(tile)``, in completion order.
        """
        def job(bounds, process):
            # Processing inside the thread lets each tile raster be freed
            # as soon as its small result is ready.
            return process(self.fetch(session, bounds, grid))

        # Threads, not processes: most of the time is spent waiting for the
        # server, and the GIL is released during network I/O and inside
        # GDAL.
        with ThreadPoolExecutor(self.max_workers) as ex:
            futures = {
                ex.submit(job, bounds, process): key
                for key, bounds, process in jobs
            }
            # result() re-raises any error from the thread here.
            for fut in as_completed(futures):
                yield futures.pop(fut), fut.result()


def _sampler(xs, ys):
    """Bind point coordinates to `RasterTile.sample` for one job."""
    return lambda tile: tile.sample(xs, ys)


def _polygons(geom):
    """Keep only the polygons of a geometry.

    An area that touches a tile along an edge or at a corner leaves lines
    and points in the intersection. Rasterized, those would mark cells.
    """
    # Twice, because a collection may hold multi-part geometries.
    parts = shapely.get_parts(shapely.get_parts(geom))
    polygonal = shapely.get_type_id(parts) == shapely.GeometryType.POLYGON
    return shapely.multipolygons(parts[polygonal])


def _cell_finder(clip, crs):
    """Bind a clip geometry to `RasterTile.to_points` for one job."""
    def process(tile):
        # A cell is inside when its centre is. This also drops any buffer
        # that `fetch` adds around the requested bounds.
        inside = geometry_mask(
            [clip],
            out_shape=tile.array.shape[:2],
            transform=tile.transform,
            invert=True,
        )
        return tile.to_points(tile.valid() & inside, crs)
    return process
