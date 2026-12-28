"""Extract the harmonized plots of one or more inventories.

Usage: ``python extract_ifn.py 2 3 4`` (all of them by default).

Each output is saved in ``ifn<number>/cleaned_ifn<number>.csv``. It has
the protected coordinates of the plots, so it must not be published.
"""
from pathlib import Path
import argparse
import logging

import pandas as pd

from ifn import Ifn2, Ifn3, IfnAccess, Inventory

ROOT = Path(__file__).resolve().parents[1]
COORDINATES_PATH = ROOT / "coordinates" / "IFN4_crs_oficial.csv"


def open_inventory(number: int) -> Inventory:
    """Return the inventory stored in its default folder."""
    folder = ROOT / f"ifn{number}"
    if number == 2:
        return Ifn2(folder)
    if number == 3:
        # IFN4 decides which of the plots set up again in IFN3 are kept.
        return Ifn3(folder, ifn4=open_inventory(4))
    return IfnAccess(folder, number)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "numbers", nargs="*", type=int, default=[2, 3, 4],
        metavar="number", help="inventories to extract: 2, 3 or 4",
    )
    args = parser.parse_args()
    if not set(args.numbers) <= {2, 3, 4}:
        parser.error("the inventories must be 2, 3 or 4")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    coordinates = (
        pd.read_csv(COORDINATES_PATH, encoding="utf-8", low_memory=False)
        .query("ccaa == 'Aragón'")
        .astype({"provincia": "Int64", "estadillo": "Int64"})
    )
    for number in args.numbers:
        inventory = open_inventory(number)
        output_path = inventory.folder / f"cleaned_ifn{number}.csv"
        inventory.build(coordinates).to_csv(
            output_path, index=False, float_format="%.2f"
        )


if __name__ == "__main__":
    main()
