"""In-memory raster returned by every tiled service."""
from dataclasses import dataclass

from affine import Affine
from rasterio.transform import rowcol
import geopandas as gpd
import numpy as np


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
        xs, ys = self.transform @ (cols + 0.5, rows + 0.5)  # type: ignore[operator]
        values = self.array[rows, cols]
        return gpd.GeoDataFrame(
            dict(zip(self.band_names, values.T)),
            geometry=gpd.points_from_xy(xs, ys),
            crs=crs,
        )
