"""Rasters in memory, from the tiled services, and rasters on disk."""
from dataclasses import dataclass
from pathlib import Path

from affine import Affine
from rasterio.transform import rowcol
import geopandas as gpd
import numpy as np
import rasterio


@dataclass
class RasterTile:
    """One downloaded tile, with its georeferencing.

    Attributes
    ----------
    array : numpy.ndarray
        Raster values, shape (rows, cols, bands).
    transform : affine.Affine
        Transform of ``array``.
    band_names : tuple of str
        Name of each band, in the order of the last axis of ``array``.
    nodata : float, optional
        Value converted to NaN when sampling.
    """
    array: np.ndarray
    transform: Affine
    band_names: tuple[str, ...]
    nodata: float | None = None

    def __post_init__(self):
        if self.array.ndim == 2:
            self.array = self.array[..., np.newaxis]
        n_bands = self.array.shape[2]
        if len(self.band_names) != n_bands:
            raise ValueError(
                f"Expected {n_bands} band names, got {len(self.band_names)}"
            )

    def sample(self, xs, ys):
        """Read the raster values at point coordinates.

        Parameters
        ----------
        xs, ys : numpy.ndarray
            Point coordinates, in the raster CRS.

        Returns
        -------
        numpy.ndarray
            Sampled values, shape (len(xs), bands). Points outside the
            raster or on nodata cells are NaN.
        """
        height, width, n_bands = self.array.shape
        rows, cols = rowcol(self.transform, xs, ys)
        rows, cols = np.asarray(rows), np.asarray(cols)

        # Out-of-range indices would wrap around (negative) or raise, so
        # those points are left as NaN instead.
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)

        sampled = self.array[rows[inside], cols[inside]]
        block = sampled.astype(np.float64)
        if self.nodata is not None and not np.isnan(self.nodata):
            block[sampled == self.nodata] = np.nan

        values = np.full((len(xs), n_bands), np.nan)
        values[inside] = block
        return values

    def valid(self):
        """Return the cells that hold data in every band.

        Returns
        -------
        numpy.ndarray
            Boolean mask, shape (rows, cols). False where any band is NaN
            or ``nodata``.
        """
        invalid = np.zeros(self.array.shape[:2], dtype=bool)
        if np.issubdtype(self.array.dtype, np.floating):
            invalid |= np.isnan(self.array).any(axis=2)
        if self.nodata is not None and not np.isnan(self.nodata):
            invalid |= (self.array == self.nodata).any(axis=2)
        return ~invalid

    def to_points(self, mask, crs):
        """Turn the selected cells into points at their centres.

        Parameters
        ----------
        mask : numpy.ndarray
            Boolean array, shape (rows, cols). True for the cells to keep.
        crs : int
            EPSG code of ``transform``.

        Returns
        -------
        geopandas.GeoDataFrame
            One row per selected cell, in row-major order, with one column
            per band. The columns keep the array dtype.
        """
        rows, cols = np.nonzero(mask)
        # affine accepts coordinate arrays, but its overloads type only floats.
        xs, ys = self.transform @ (cols + 0.5, rows + 0.5)
        values = self.array[rows, cols]
        return gpd.GeoDataFrame(
            dict(zip(self.band_names, values.T)),
            geometry=gpd.points_from_xy(xs, ys),
            crs=crs,
        )


def sample_raster(
    pnts: gpd.GeoDataFrame,
    path: str | Path,
    band_name: str,
    col_name: str
) -> gpd.GeoDataFrame:
    """Add a band of a raster on disk as a column at each point.

    Only the blocks under the points are read, so the raster can be much
    larger than the memory available.

    Parameters
    ----------
    pnts : geopandas.GeoDataFrame
        Point geometries, in any CRS.
    path : str or pathlib.Path
        Raster to sample.
    band_name : str
        Name of the band to retrieve. Ignored if the raster has no band
        names, in which case the first band is used.
    col_name : str
        Name of the new column.

    Returns
    -------
    geopandas.GeoDataFrame
        Copy of ``pnts`` with the column ``col_name``, as float. Points
        outside the raster or on nodata cells are NaN.

    Raises
    ------
    ValueError
        If the raster has band names and ``band_name`` is not one of them.
    """
    with rasterio.open(path) as src:
        names = src.descriptions
        if band_name in names:
            band = names.index(band_name) + 1
        elif not any(names):
            band = 1
        else:
            raise ValueError(f"Band {band_name!r} not in {path}: {names}")

        xy = pnts.to_crs(src.crs).get_coordinates().to_numpy()
        values = np.ma.stack(list(src.sample(xy, indexes=band, masked=True)))

    return pnts.assign(
        **{col_name: values[:, 0].astype(float).filled(np.nan)}
    )
