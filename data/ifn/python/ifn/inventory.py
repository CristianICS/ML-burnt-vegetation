"""Build one harmonized table of plots per inventory."""
from abc import ABC, abstractmethod
from pathlib import Path
import logging
import re

import pandas as pd

from .readers import read_access, read_dbf
from .schema import ACCESS_TABLES, IFN2_TABLES, PLOT_ID, harmonize

logger = logging.getLogger(__name__)

COORDINATES = ["X_ETRS89_H30", "Y_ETRS89_H30"]

OUTPUT_COLUMNS = [
    "ifn",
    *PLOT_ID,
    "year",
    "fcc_pct",
    "sp1",
    "sp2",
    "sp1_cover_pct",
    "sp1_mean_ht_cm",
    "shrub_mean_ht_cm",
    "shrub_fcc_sum_pct",
    *COORDINATES,
]

# Wide limits, meant to detect wrong units. The shrub cover is a sum over
# species, so it has no upper limit of 100.
VALID_RANGES = {
    "fcc_pct": (0, 100),
    "sp1_cover_pct": (10, 100),
    "sp1_mean_ht_cm": (100, 6000),
    "shrub_mean_ht_cm": (10, 1000),
}


class Inventory(ABC):
    """Steps shared by every inventory.

    Subclasses define how to read a table and, when the species are not
    stored in the plots table, how to build the plots.

    Parameters
    ----------
    folder : pathlib.Path
        Folder with the databases of every province.
    number : int
        Inventory number.
    tables : dict
        Name and schema of the ``plots``, ``trees`` and ``shrubs`` tables.
    years : tuple of int
        First and last valid survey years, both included.
    """

    def __init__(self, folder: Path, number: int, tables: dict, years: tuple):
        self.folder = Path(folder)
        self.number = number
        self.tables = tables
        self.years = years

    @abstractmethod
    def read(self, table: str, columns: list[str]) -> pd.DataFrame:
        """Read the original columns of a table for all the provinces."""

    def load(self, key: str) -> pd.DataFrame:
        """Read and harmonize one of the tables in ``self.tables``."""
        table, schema = self.tables[key]
        raw = self.read(table, [column.source for column in schema.values()])
        return harmonize(raw, schema)

    def plots(self) -> pd.DataFrame:
        """Return one row per plot, with its two main species."""
        return self.load("plots")

    def tree_heights(self) -> pd.DataFrame:
        """Return the mean tree height by plot and species."""
        return (
            self.load("trees")
            .query("height_cm > 0")
            .groupby([*PLOT_ID, "species"], as_index=False)
            .agg(sp1_mean_ht_cm=("height_cm", "mean"))
            .rename(columns={"species": "sp1"})
        )

    def shrub_stats(self) -> pd.DataFrame:
        """Return the mean height and total cover of the shrubs by plot."""
        shrubs = self.load("shrubs").groupby(PLOT_ID)
        return pd.DataFrame({
            "shrub_mean_ht_cm": shrubs["height_cm"].mean(),
            # Without min_count, plots with no measured cover would sum 0.
            "shrub_fcc_sum_pct": shrubs["fcc_pct"].sum(min_count=1),
        }).reset_index()

    def build(self, coordinates: pd.DataFrame) -> pd.DataFrame:
        """Build the harmonized table.

        Plots with an invalid year or without coordinates are dropped.

        Parameters
        ----------
        coordinates : pandas.DataFrame
            Official coordinates, with the ``PLOT_ID`` columns as integers.

        Returns
        -------
        pandas.DataFrame
            One row per plot, with the columns in ``OUTPUT_COLUMNS``.
        """
        plots = self.plots()
        valid_year = plots["year"].between(*self.years).fillna(False)
        merged = (
            plots[valid_year]
            # Only the trees of the main species define the height.
            .merge(
                self.tree_heights(),
                on=[*PLOT_ID, "sp1"],
                how="left",
                validate="1:1",
            )
            .merge(self.shrub_stats(), on=PLOT_ID, how="left", validate="1:1")
            .merge(
                coordinates[[*PLOT_ID, *COORDINATES]],
                on=PLOT_ID,
                how="left",
                validate="1:1",
            )
            .assign(ifn=self.number)
        )
        located = merged.dropna(subset=COORDINATES)
        logger.info(
            "IFN%d: %d plots read, %d dropped by year, "
            "%d dropped without coordinates, %d kept",
            self.number,
            len(plots),
            (~valid_year).sum(),
            len(merged) - len(located),
            len(located),
        )
        output = located[OUTPUT_COLUMNS].reset_index(drop=True)
        self._check(output)
        return output

    def _check(self, plots: pd.DataFrame) -> None:
        """Raise an error if a value is out of its valid range."""
        for name, limits in VALID_RANGES.items():
            values = plots[name].dropna()
            invalid = values[~values.between(*limits)]
            if len(invalid):
                raise ValueError(
                    f"IFN{self.number}: {len(invalid)} values of {name} "
                    f"out of {limits}, e.g. {invalid.iloc[0]}"
                )


class Ifn2(Inventory):
    """Second inventory, stored as one DBF file per table and province."""

    def __init__(self, folder: Path):
        super().__init__(folder, 2, IFN2_TABLES, years=(1990, 1995))

    def read(self, table: str, columns: list[str]) -> pd.DataFrame:
        paths = sorted(self.folder.glob(f"**/{table}*.DBF"))
        if not paths:
            raise FileNotFoundError(f"No {table} tables in {self.folder}")
        return pd.concat(
            [read_dbf(path, columns) for path in paths], ignore_index=True
        )


class IfnAccess(Inventory):
    """Third and fourth inventories, one Access database per province."""

    YEARS = {3: (1997, 2007), 4: (2008, 2024)}

    # Revisited plots whose previous location was found.
    FOUND_FILTER = "Cla = 'A' AND Subclase = '1'"

    # A plot can have several subclasses, so every table needs this filter
    # for PLOT_ID to be unique.
    PLOT_FILTER = f"Cla = 'N' OR ({FOUND_FILTER})"

    def __init__(self, folder: Path, number: int):
        super().__init__(folder, number, ACCESS_TABLES, self.YEARS[number])

    def read(
        self, table: str, columns: list[str], where: str | None = None
    ) -> pd.DataFrame:
        """Read and filter a table.
        
        Filtered by ``PLOT_FILTER`` unless ``where`` is set.
        """
        paths = sorted(
            path for path in self.folder.glob("**/Ifn*")
            if path.suffix.lower() in {".mdb", ".accdb"}
        )
        if not paths:
            raise FileNotFoundError(f"No Access databases in {self.folder}")
        # Only PCParcelas has the province in IFN3, so it is always taken
        # from the file name, e.g. Ifn3p22.
        stored = [name for name in columns if name != "Provincia"]
        return pd.concat(
            [
                read_access(path, table, stored, where or self.PLOT_FILTER)
                .assign(Provincia=self._province_code(path))
                for path in paths
            ],
            ignore_index=True,
        )

    def plot_ids(self, where: str) -> pd.MultiIndex:
        """Return the ``PLOT_ID`` of the plots that meet a WHERE clause."""
        table, schema = self.tables["plots"]
        schema = {name: schema[name] for name in PLOT_ID}
        raw = self.read(
            table, [column.source for column in schema.values()], where
        )
        return pd.MultiIndex.from_frame(harmonize(raw, schema))

    @staticmethod
    def _province_code(path: Path) -> int:
        match = re.match(r"Ifn\dp(\d{2})", path.stem, re.IGNORECASE)
        if match is None:
            raise ValueError(f"No province code in the file name: {path}")
        return int(match[1])

    def plots(self) -> pd.DataFrame:
        species = self.load("species")
        first = species[species["position"] == 1].rename(
            columns={"species": "sp1", "cover_pct": "sp1_cover_pct"}
        )
        second = species[species["position"] == 2].rename(
            columns={"species": "sp2"}
        )
        # Left joins keep the plots without tree species, as in IFN2.
        return (
            self.load("plots")
            .merge(
                first[[*PLOT_ID, "sp1", "sp1_cover_pct"]],
                on=PLOT_ID,
                how="left",
                validate="1:1",
            )
            .merge(
                second[[*PLOT_ID, "sp2"]],
                on=PLOT_ID,
                how="left",
                validate="1:1",
            )
        )


class Ifn3(IfnAccess):
    """Third inventory, limited to the locations that IFN4 could revisit.

    The official coordinates are those of IFN4. Plots that moved have two
    records in IFN3, and IFN4 revisited the new location (``3E``) instead
    of the IFN2 one (``3C``). Plots that were set up again, because their
    IFN2 location was not found, are only kept if IFN4 found them.

    Parameters
    ----------
    folder : pathlib.Path
        Folder with the IFN3 databases.
    ifn4 : IfnAccess
        Fourth inventory, used to check the plots that were set up again.
    """

    RESET_FILTER = "Cla = 'A' AND Subclase IN ('4', '4C', '6C')"
    PLOT_FILTER = (
        f"{IfnAccess.PLOT_FILTER} OR (Cla = 'A' AND Subclase = '3E') "
        f"OR ({RESET_FILTER})"
    )

    def __init__(self, folder: Path, ifn4: IfnAccess):
        super().__init__(folder, 3)
        self.ifn4 = ifn4

    def plots(self) -> pd.DataFrame:
        plots = super().plots()
        index = pd.MultiIndex.from_frame(plots[PLOT_ID])
        reset = index.isin(self.plot_ids(self.RESET_FILTER))
        found = index.isin(self.ifn4.plot_ids(self.ifn4.FOUND_FILTER))
        logger.info(
            "IFN3: %d of %d plots set up again were found by IFN4",
            (reset & found).sum(),
            reset.sum(),
        )
        return plots[~reset | found]
