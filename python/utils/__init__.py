"""Download raster data from web services by tiles and sample it at points."""
from .dem import DEMService, extract_dem_values
from .http import make_session
from .illumination import add_sun_geometry, illumination
from .landsat import NDVIService, add_ndvi
from .points import thin_by_distance
from .raster import RasterTile, sample_raster
from .reflectance import seasonal_reflectance
from .services import TiledService
from .siose import BARE_SOIL, YEARS, SioseService
from .tiles import Grid, assign_points_to_tiles, create_tiles
from .plots import dotplot_figure

__all__ = [
    "BARE_SOIL",
    "DEMService",
    "Grid",
    "NDVIService",
    "RasterTile",
    "SioseService",
    "TiledService",
    "YEARS",
    "add_ndvi",
    "add_sun_geometry",
    "assign_points_to_tiles",
    "create_tiles",
    "extract_dem_values",
    "illumination",
    "make_session",
    "sample_raster",
    "seasonal_reflectance",
    "thin_by_distance",
    "dotplot_figure"
]

__version__ = "0.1.0"
__author__ = "Cristian Iranzo"
__email__ = "c.iranzo@unizar.es"
