from dataclasses import dataclass
from collections.abc import Callable
import re

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


@dataclass(frozen=True)
class Group:
    """Style and membership rule for one vegetation group."""
    name: str
    color: str
    marker: str
    rule: Callable[[np.ndarray], np.ndarray]

    def mask(self, codes: np.ndarray) -> np.ndarray:
        """Boolean mask of the observations that belong to this group."""
        return self.rule(codes)

    def legend_handle(self) -> Line2D:
        return Line2D(
            [], [],
            linestyle="none",
            marker=self.marker,
            color=self.color,
            label=self.name
        )


GROUPS = (
    Group("Sparse vegetation", "#ACACAC", "o", lambda e: e == 20),
    Group("Tree",              "#666B6F", "s", lambda e: e < 10),
    Group("Shrub",             "#212529", "^", lambda e: (e > 10) & (e < 20))
)


def dot_plot(ax, values, y, masks, title):
    """Cleveland dot plot: one dot per observation at its sorted rank."""
    for group, mask in masks:
        ax.plot(
            values[mask],
            y[mask],
            linestyle="none",
            marker=group.marker,
            color=group.color,
            markersize=3
        )

    ax.set_xlabel("Value")
    ax.grid(True, axis="x", linestyle="--", alpha=0.6)
    ax.set_title(title)


def dotplot_figure(
    df,
    cols,
    nrows,
    ncols,
    sort_by="dem",
    group_col="veg_class",
    output_path=None
):
    """
    Create a grid of Cleveland dot plots to detect outliers.

    Each panel shows one variable. Observations are ordered by the values of
    ``sort_by`` (the same order in every panel, so the y-axis is shared) and
    drawn as dots colored and shaped by vegetation group. Values are plotted
    as they appear in ``df``, without any rescaling.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset containing every column in ``cols``, plus ``sort_by`` and
        ``group_col``. It is not modified.
    cols : list of str
        Names of the predictors to plot, one panel each, in the given order
        (e.g. Landsat-derived bands, ``dem``, ``slope``).
    nrows : int
        Number of rows in the subplot grid.
    ncols : int
        Number of columns in the subplot grid.
    sort_by : str, default "dem"
        Column used to order the observations along the y-axis. NaNs are
        placed last.
    group_col : str, default "veg_class"
        Column with the class codes used to assign observations to the groups
        defined in the module-level ``GROUPS``. Observations that match no
        group are not drawn.
    output_path : str or pathlib.Path, optional
        If given, the figure is saved to this path with ``fig.savefig``
        (200 dpi). If None, nothing is written to disk.

    Returns
    -------
    matplotlib.figure.Figure
        The figure with ``nrows * ncols`` axes. Unused axes are hidden.

    Raises
    ------
    ValueError
        If ``len(cols)`` exceeds ``nrows * ncols``.
    KeyError
        If any required column is missing from ``df``.

    Notes
    -----
    Group membership rules, colors and markers come from the module-level
    ``GROUPS`` tuple of ``Group`` dataclass instances. The figure is closed
    before it is returned, so it will not be displayed again automatically.

    Examples
    --------
    >>> fig = dotplot_figure(dataset, lcols + global_pred, nrows=4, ncols=5,
    ...                      output_path="dotplots.png")
    """
    cols = list(cols)
    if len(cols) > nrows * ncols:
        raise ValueError(
            f"{len(cols)} columns do not fit in a {nrows}x{ncols} grid"
        )

    # Copy only what is needed.
    needed = list(dict.fromkeys(cols + [sort_by, group_col]))
    data = df[needed].copy()

    # Sort once; NaNs go last.
    data = data.iloc[np.argsort(data[sort_by].to_numpy())]
    y = np.arange(len(data))

    # Group masks once.
    e = data[group_col].to_numpy()
    masks = [(g, g.mask(e)) for g in GROUPS]

    fig, axs = plt.subplots(
        nrows,
        ncols,
        figsize=(3.2 * ncols, 3.2 * nrows),
        sharey=True,
        squeeze=False,
        layout="constrained"
    )

    for ax, col in zip(axs.flat, cols):
        dot_plot(ax, data[col].to_numpy(), y, masks, col)
    for ax in axs.flat[len(cols):]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel(f"Observation (sorted by {sort_by})")

    handles = [g.legend_handle() for g in GROUPS]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))

    if output_path is not None:
        fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return fig
