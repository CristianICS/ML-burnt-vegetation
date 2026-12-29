"""Seasonal reflectance of the label points, from their observation tables."""
import pandas as pd

BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
KEYS = ["point_id", "year"]
# First and last day of each season, both included.
SEASONS = {
    "spring": ("03-01", "05-31"),
    "summer": ("06-01", "08-31"),
    "summerlong": ("05-01", "08-31"),
}


def seasonal_reflectance(path):
    """Reduce a table of observations to one row per point and year.

    Each value is the median of the usable observations of the season, which
    resists leftover clouds. The seasons overlap, so an observation can count
    in more than one.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV with one row per point and image, and the columns ``point_id``,
        ``year``, ``date`` (``YYYY-MM-DD``), ``usable`` and ``BANDS``.

    Returns
    -------
    pandas.DataFrame
        Columns ``KEYS`` and one per band and season, such as
        ``blue_spring``. Seasons without usable observations are NaN, and
        points without any in all the seasons have no row.
    """
    obs = pd.read_csv(path, usecols=[*KEYS, "date", "usable", *BANDS])
    obs = obs[obs["usable"]]
    # ISO dates sort as text, so the seasons need no date parsing.
    month_day = obs["date"].str[5:]
    medians = {
        season: obs[month_day.between(*window)].groupby(KEYS)[BANDS].median()
        for season, window in SEASONS.items()
    }
    table = pd.concat(medians, axis=1)
    table.columns = [f"{band.lower()}_{season}" for season, band in table]
    return table.reset_index()
