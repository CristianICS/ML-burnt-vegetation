"""Land cover classes from the IGN (Spain) historic SIOSE WMS.

The service stores SIOSE as polygons and only serves them as rendered
images, so each class is recognised by its fill colour in the ``codiige``
style. The server is a GeoServer, whose vendor parameters make that
decoding exact: only the requested classes are drawn, and without
antialiasing.

Unlike a WCS, a WMS rasterizes the polygons onto whatever grid is
requested, so there is no server grid to align to.
"""
from io import BytesIO
import xml.etree.ElementTree as ET

from PIL import Image
from rasterio.transform import from_bounds
import numpy as np
import requests

from .raster import RasterTile
from .services import TiledService

YEARS = (2005, 2009, 2011, 2014)

# Fill colour of each class in the "codiige" style, by CODIIGE code. The
# full table is in GetLegendGraphic with format=application/json.
BARE_SOIL = {
    352: (217, 214, 199),  # Roquedo
    354: (210, 242, 194),  # Suelo desnudo
}

# Beyond this scale the style draws nothing, and the server returns empty
# images instead of an error.
MAX_SCALE = 150_000
# Pixel size, in metres, that the OGC standards use to turn a cell size
# into a map scale.
OGC_PIXEL_SIZE = 0.00028

NODATA = 0

OGC_NS = {"ogc": "http://www.opengis.net/ogc"}


class SioseService(TiledService):
    """SIOSE land cover of one year, limited to a set of classes.

    The single band, ``codiige``, holds the CODIIGE code of the pixels in
    ``classes`` and `NODATA` everywhere else.

    Parameters
    ----------
    year : int
        SIOSE edition, one of `YEARS`.
    res : float, default 10
        Cell size in metres. At most 42 m, the coarsest cell size at which
        the style is still drawn.
    classes : dict of int to tuple of int, default BARE_SOIL
        RGB fill colour of each CODIIGE code to keep.
    max_px : int, default 4000
        Maximum number of cells per tile side. The server refuses images
        that need more than 64 MiB to render, about 4096 px a side.
    max_workers : int, default 4
        Number of tiles downloaded at the same time.
    """
    url = "https://servicios.idee.es/wms-inspire/ocupacion-suelo-historico"
    crs = 25830
    band_names = ("codiige",)

    def __init__(
        self, year, res=10, classes=BARE_SOIL, max_px=4000, max_workers=4
    ):
        if year not in YEARS:
            raise ValueError(
                f"No SIOSE edition for {year}; use one of {YEARS}."
            )
        if res / OGC_PIXEL_SIZE > MAX_SCALE:
            raise ValueError(
                f"At {res} m per cell the scale is beyond 1:{MAX_SCALE:,}"
                " and the server draws nothing."
            )
        colours = list(classes.values())
        if len(set(colours)) != len(colours):
            raise ValueError("Each class needs a different colour.")
        super().__init__(res=res, max_px=max_px, max_workers=max_workers)
        self.year = year
        self.classes = dict(classes)

    def fetch(self, session, bounds, grid):
        """Render the classes over ``bounds`` and decode their colours."""
        minx, miny, maxx, maxy = bounds
        width = round((maxx - minx) / grid.res)
        height = round((maxy - miny) / grid.res)
        codes = ",".join(f"'{code}'" for code in self.classes)
        params = {
            "service": "WMS",
            "version": "1.3.0",
            "request": "GetMap",
            "layers": f"siose{self.year}",
            "styles": "codiige",
            # EPSG:25830 is easting/northing, so the 1.3.0 axis order rule
            # leaves the bbox in x, y order.
            "crs": f"EPSG:{self.crs}",
            "bbox": f"{minx},{miny},{maxx},{maxy}",
            "width": width,
            "height": height,
            # PNG is lossless and much smaller than the uncompressed TIFF
            # the server writes. The georeferencing comes from the request.
            "format": "image/png",
            "transparent": "true",
            # Drawing only the wanted classes keeps other land covers from
            # being downloaded at all. Without antialiasing, every drawn
            # pixel has the exact fill colour of its class.
            "cql_filter": f"codiige IN ({codes})",
            "format_options": "antialias:none",
        }
        try:
            response = session.get(self.url, params=params, timeout=120)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"WMS request failed: {exc}") from exc

        rgba = _read_image(response)
        if rgba.shape[:2] != (height, width):
            raise RuntimeError(
                f"Requested {width} x {height} px, got"
                f" {rgba.shape[1]} x {rgba.shape[0]}."
            )
        return RasterTile(
            _decode(rgba, self.classes),
            # In a WMS the bbox is the outer edge of the border pixels.
            from_bounds(*bounds, width, height),
            self.band_names,
            nodata=NODATA,
        )


def _read_image(response):
    """Read a GetMap response as an RGBA array.

    Raises
    ------
    RuntimeError
        If the server returned an exception report instead of an image.
    """
    content_type = response.headers.get("Content-Type", "")
    # GeoServer reports errors such as an oversized image with status 200
    # and an XML body, so the status alone does not catch them.
    if not content_type.startswith("image/"):
        raise RuntimeError(f"GetMap failed: {_exception_text(response)}")
    with Image.open(BytesIO(response.content)) as img:
        return np.asarray(img.convert("RGBA"))


def _exception_text(response):
    """Extract the messages of an OGC exception report."""
    try:
        root = ET.fromstring(response.content)
    except ET.ParseError:
        return response.text[:500]
    messages = [
        (exc.text or "").strip()
        for exc in root.iterfind(".//ogc:ServiceException", OGC_NS)
    ]
    return " ".join(messages) or response.text[:500]


def _decode(rgba, classes):
    """Turn class colours into class codes.

    Parameters
    ----------
    rgba : numpy.ndarray
        Rendered image, shape (rows, cols, 4).
    classes : dict of int to tuple of int
        RGB colour of each class code.

    Returns
    -------
    numpy.ndarray
        Class code of each pixel, shape (rows, cols). Transparent pixels and
        colours not in ``classes`` are `NODATA`.
    """
    keys = np.array([_pack(*rgb) for rgb in classes.values()], np.uint32)
    codes = np.array(list(classes), np.uint16)
    order = np.argsort(keys)
    keys, codes = keys[order], codes[order]

    out = np.full(rgba.shape[:2], NODATA, np.uint16)
    # Only the requested classes are drawn, so the opaque pixels are few and
    # decoding just those keeps memory low on large tiles.
    opaque = rgba[..., 3] > 0
    rgb = rgba[opaque][:, :3].astype(np.uint32)
    packed = _pack(rgb[:, 0], rgb[:, 1], rgb[:, 2])

    idx = np.searchsorted(keys, packed).clip(max=len(keys) - 1)
    out[opaque] = np.where(keys[idx] == packed, codes[idx], NODATA)
    return out


def _pack(r, g, b):
    """Pack RGB channels into one integer, so a colour compares at once."""
    return (r << 16) | (g << 8) | b
