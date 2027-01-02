"""Dataset for the classification of burnt vegetation.

The output has one row per label point, with the seasonal reflectance, the
terrain and the lithology as predictors. Predictors without data are kept as
NaN, because the complete rows depend on the seasons that a model uses.

There are two outputs with the same rows. ``OUTPUT`` is private, because it has
the official coordinates of the National Forest Inventory. ``PUBLIC_OUTPUT``
has no coordinates. ``label_id`` identifies each label in both.
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd

from utils import DEMService, sample_raster, seasonal_reflectance
from utils.reflectance import BANDS, SEASONS

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "labels" / "labels.gpkg"
PREDICTORS = ROOT / "data" / "predictor_variables"
REFLECTANCE = PREDICTORS / "reflectance"
GEOLOGY = PREDICTORS / "geologia" / "geologia.tif"
OUTPUT = ROOT / "results" / "training_dataset.gpkg"
PUBLIC_OUTPUT = ROOT / "results" / "training_dataset_public.csv"
# Labels picked to balance the classes, from notebooks/balance_labels.ipynb.
# Private: it has the official coordinates of the NFI.
SELECTION = ROOT / "data" / "labels" / "balanced_labels.csv"

# Code of "Sparse vegetation" in label_codes.csv.
BARE_GROUND = 20
# Layers of labels.gpkg to include, with the columns they don't have.
LAYERS = {
    "manually_digitized": {},
    "bare_ground_manually": {
        "veg_class": BARE_GROUND,
        "veg_class_rc": BARE_GROUND,
    },
    "bare_ground_siose": {
        "veg_class": BARE_GROUND,
        "veg_class_rc": BARE_GROUND,
    },
}
# Layers with reflectance only for their selected labels, which are the only
# ones kept.
SELECTED_ONLY = ["bare_ground_siose"]
LABEL_COLUMNS = ["source", "point_id", "year", "veg_class", "veg_class_rc"]
# Labels of the National Forest Inventory, from
# notebooks/select_ifn_labels.ipynb. Private: it has the official coordinates.
NFI_PLOTS = ROOT / "data" / "ifn" / "nfi_plots.csv"
NFI_SOURCE = "nfi_plots"
NFI_CRS = 25830
# Columns of the NFI labels that the other layers don't have, kept to filter
# them by type and tier.
NFI_COLUMNS = ["plot_id", "ifn", "type", "tier"]


def read_layer(layer, classes):
    """Read a label layer with the columns shared by all of them.

    Parameters
    ----------
    layer : str
        Layer of ``labels.gpkg``.
    classes : dict
        Value of each label column that the layer doesn't have.

    Returns
    -------
    geopandas.GeoDataFrame
        Columns ``LABEL_COLUMNS`` and 2D points, in the CRS of the DEM.
        ``source`` is the layer name, because ``point_id`` is only unique
        inside each layer.
    """
    pts = gpd.read_file(LABELS, layer=layer).to_crs(DEMService.crs)
    pts = pts.assign(source=layer, **classes)
    # Only some layers have Z, and the output needs a single geometry type.
    pts = pts.set_geometry(pts.geometry.force_2d())
    return pts[[*LABEL_COLUMNS, "geometry"]]


def read_nfi(path=NFI_PLOTS):
    """Read the NFI labels with the columns of `read_layer`.

    Parameters
    ----------
    path : pathlib.Path, default NFI_PLOTS
        Table with one row per plot and survey, ``x`` and ``y`` in
        EPSG:25830.

    Returns
    -------
    geopandas.GeoDataFrame
        Columns ``LABEL_COLUMNS``, ``NFI_COLUMNS`` and points, in the CRS of
        the DEM. ``plot_id`` is the same plot in every inventory.
    """
    table = pd.read_csv(path).assign(source=NFI_SOURCE)
    pts = gpd.GeoDataFrame(
        table, geometry=gpd.points_from_xy(table["x"], table["y"]), crs=NFI_CRS
    ).to_crs(DEMService.crs)
    return pts[[*LABEL_COLUMNS, *NFI_COLUMNS, "geometry"]]


def add_reflectance(pts, layer):
    """Join the seasonal reflectance of a label layer to its points.

    Parameters
    ----------
    pts : geopandas.GeoDataFrame
        Points of one layer, as returned by `read_layer`.
    layer : str
        Layer of ``labels.gpkg``, which also names the reflectance table.

    Returns
    -------
    geopandas.GeoDataFrame
        ``pts`` with one more column per band and season, in the same order.
        Points without observations are NaN. If the layer has no table yet,
        ``pts`` is returned without the new columns.

    Raises
    ------
    ValueError
        If the table has reflectance for a ``point_id`` and ``year`` that
        are not in ``pts``.
    """
    path = REFLECTANCE / f"{layer}_observations.csv"
    if not path.exists():
        print(f"{layer}: no {path.name}, reflectance left empty")
        return pts
    table = seasonal_reflectance(path)
    keys = ["point_id", "year"]
    # The left join would silently drop these rows. They mean that the table
    # belongs to another layer or to an older version of it.
    known = pd.MultiIndex.from_frame(pts[keys])
    unknown = ~pd.MultiIndex.from_frame(table[keys]).isin(known)
    if unknown.any():
        raise ValueError(
            f"{path.name}: {unknown.sum()} of {len(table)} point_id and year "
            f"pairs are not in the layer {layer}."
        )
    return pts.merge(table, on=keys, how="left", validate="one_to_one")


def add_selection(pts, path=SELECTION):
    """Mark the labels picked to balance the classes.

    Parameters
    ----------
    pts : geopandas.GeoDataFrame
        Points of all the layers.
    path : pathlib.Path, default SELECTION
        Table with the ``source``, ``point_id`` and ``year`` of each
        selected label.

    Returns
    -------
    geopandas.GeoDataFrame
        ``pts`` with the boolean column ``selected``.

    Raises
    ------
    ValueError
        If a selected label is not in ``pts``.
    """
    keys = ["source", "point_id", "year"]
    selection = pd.MultiIndex.from_frame(pd.read_csv(path, usecols=keys)[keys])
    labels = pd.MultiIndex.from_frame(pts[keys])
    missing = ~selection.isin(labels)
    if missing.any():
        raise ValueError(
            f"{path.name}: {missing.sum()} of {len(selection)} labels don't "
            "exist. Run balance_labels.ipynb again."
        )
    return pts.assign(selected=labels.isin(selection))


def add_ids(pts):
    """Add the identifiers of the label and of its place.

    Parameters
    ----------
    pts : geopandas.GeoDataFrame
        Points of all the layers, in a CRS in metres.

    Returns
    -------
    geopandas.GeoDataFrame
        ``pts`` with ``label_id``, the ``source`` and ``point_id`` of the
        label, which doesn't change between runs, and ``location_id``, shared
        by all the years of a place. ``location_id`` can change between runs,
        so it is only for grouping, never for joining.
    """
    # Rounding to 1 m absorbs the differences left by the reprojection.
    places = pd.MultiIndex.from_arrays(
        [pts.geometry.x.round(), pts.geometry.y.round()]
    )
    label_id = pts["source"] + ":" + pts["point_id"].astype(str)
    # Numbered by order of appearance. Sorting them by coordinates would
    # reveal the position of the NFI plots in the public output.
    return pts.assign(label_id=label_id, location_id=pd.factorize(places)[0])


def coverage(dataset):
    """Count the rows with every predictor, for each layer and class.

    Parameters
    ----------
    dataset : geopandas.GeoDataFrame
        Points of all the layers, with all the predictors.

    Returns
    -------
    pandas.DataFrame
        One row per ``source`` and ``veg_class_rc``. ``points`` has all the
        rows, and the column of each season those without empty values in its
        bands, the terrain and the lithology.
    """
    complete = {"points": pd.Series(True, index=dataset.index)}
    for season in SEASONS:
        bands = [f"{band.lower()}_{season}" for band in BANDS]
        predictors = [*bands, *DEMService.band_names, "acibasi"]
        complete[season] = dataset[predictors].notna().all(axis=1)
    groups = [dataset["source"], dataset["veg_class_rc"]]
    return pd.DataFrame(complete).groupby(groups).sum()


if __name__ == "__main__":
    layers = [
        add_reflectance(read_layer(layer, classes), layer)
        for layer, classes in LAYERS.items()
    ]
    if NFI_PLOTS.exists():
        layers.append(add_reflectance(read_nfi(), NFI_SOURCE))
    else:
        print(f"No {NFI_PLOTS.name}, the NFI labels are left out")
    dataset = add_selection(pd.concat(layers, ignore_index=True))
    is_kept = dataset["selected"] | ~dataset["source"].isin(SELECTED_ONLY)
    dataset = add_ids(dataset[is_kept].reset_index(drop=True))
    dataset = DEMService().extract(dataset)
    dataset = sample_raster(dataset, GEOLOGY, "ACIBASI", "acibasi")
    dataset.to_file(OUTPUT, layer="dataset")
    dataset.drop(columns="geometry").to_csv(PUBLIC_OUTPUT, index=False)
    print(coverage(dataset).to_string())
