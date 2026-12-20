"""Read single tables from the inventory databases."""
from contextlib import closing
from pathlib import Path

from dbfread import DBF
import pandas as pd
import pyodbc

ACCESS_DRIVER = "{Microsoft Access Driver (*.mdb, *.accdb)}"


def read_dbf(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read some columns of a DBF table."""
    return pd.DataFrame(iter(DBF(str(path))))[columns]


def read_access(
    path: Path, table: str, columns: list[str], where: str
) -> pd.DataFrame:
    """Read some columns of an Access table, filtered by a WHERE clause."""
    query = f"SELECT {', '.join(columns)} FROM {table} WHERE {where}"
    connection = pyodbc.connect(
        DRIVER=ACCESS_DRIVER, DBQ=str(path), READONLY=True
    )
    with closing(connection):
        rows = connection.execute(query).fetchall()
    return pd.DataFrame.from_records(rows, columns=columns)
