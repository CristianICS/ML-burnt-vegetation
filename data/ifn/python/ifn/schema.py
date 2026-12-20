"""Column schemas of the inventory tables.

A schema maps each harmonized column name to the ``Column`` that describes
its source: original name, output type and unit conversion.
"""
from dataclasses import dataclass, field

import pandas as pd

# Columns that identify a plot in every inventory.
PLOT_ID = ["provincia", "estadillo"]


@dataclass(frozen=True)
class Column:
    """Source and conversion of one harmonized column.

    The conversion is applied in this order: ``recode``, ``scale``,
    ``offset`` and ``dtype``.

    Parameters
    ----------
    source : str
        Column name in the original table.
    dtype : str
        Nullable pandas type of the output.
    scale : float
        Factor that converts the original units.
    offset : float
        Value added after scaling.
    recode : dict
        Original values to replace, as ``{old: new}``.
    """
    source: str
    dtype: str = "Int64"
    scale: float = 1
    offset: float = 0
    recode: dict = field(default_factory=dict)


def harmonize(raw: pd.DataFrame, schema: dict[str, Column]) -> pd.DataFrame:
    """Rename and convert the columns of a table according to its schema.

    Blank strings become missing values. Any other text that is not a
    number raises an error.

    Parameters
    ----------
    raw : pandas.DataFrame
        Table with the original columns.
    schema : dict of str to Column
        Harmonized columns to create.

    Returns
    -------
    pandas.DataFrame
        One column per schema entry, in the same order.
    """
    converted = {}
    for name, column in schema.items():
        values = raw[column.source]
        if not pd.api.types.is_numeric_dtype(values):
            values = values.astype("string").str.strip().replace("", pd.NA)
        try:
            values = pd.to_numeric(values, errors="raise")
        except ValueError as error:
            raise ValueError(f"Column {column.source}: {error}") from error
        values = values.replace(column.recode)
        converted[name] = (
            (values * column.scale + column.offset).astype(column.dtype)
        )
    return pd.DataFrame(converted)


_IFN2_ID = {
    "provincia": Column("PROVINCIA"),
    "estadillo": Column("ESTADILLO"),
}

# Each entry holds the table name and its schema.
IFN2_TABLES = {
    "plots": ("DATEST", {
        **_IFN2_ID,
        # Years are stored with two digits.
        "year": Column("ANO", offset=1900),
        "fcc_pct": Column("FRACCION2"),
        "sp1": Column("ESPECIE1"),
        "sp2": Column("ESPECIE2"),
        # Cover is stored in tens of percent, where 0 means 100 %.
        "sp1_cover_pct": Column("OCUPA12", scale=10, recode={0: 10}),
    }),
    "trees": ("IIFL00BD", {
        **_IFN2_ID,
        "species": Column("ESPECIE"),
        # Metres.
        "height_cm": Column("HTOTAL", "Float64", scale=100),
    }),
    "shrubs": ("MATORR", {
        **_IFN2_ID,
        "fcc_pct": Column("FRACCAB"),
        # Decimetres.
        "height_cm": Column("ALTUMED", "Float64", scale=10),
    }),
}

_ACCESS_ID = {
    "provincia": Column("Provincia"),
    "estadillo": Column("Estadillo"),
}

# IFN3 and IFN4 share the same structure.
ACCESS_TABLES = {
    "plots": ("PCParcelas", {
        **_ACCESS_ID,
        "year": Column("Ano"),
        "fcc_pct": Column("FccArb"),
    }),
    "species": ("PCEspParc", {
        **_ACCESS_ID,
        "position": Column("PosEsp"),
        "species": Column("Especie"),
        # Tens of percent, from 1 to 10.
        "cover_pct": Column("Ocupa", scale=10),
    }),
    "trees": ("PCMayores", {
        **_ACCESS_ID,
        "species": Column("Especie"),
        # Metres.
        "height_cm": Column("Ht", "Float64", scale=100),
    }),
    "shrubs": ("PCMatorral", {
        **_ACCESS_ID,
        "fcc_pct": Column("Fcc"),
        # Decimetres.
        "height_cm": Column("Hm", "Float64", scale=10),
    }),
}
