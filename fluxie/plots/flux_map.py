from typing import Literal, Tuple, get_args

import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
import logging

from fluxie.operators.flux_align_dataset import align_map_data
from fluxie.operators.flux_combine import combine_map_dataset
from fluxie.operators.flux_map_diff import define_var_plot, make_model_diff_ds
from fluxie.operators.flux_map_resample import resample_over_period
from fluxie.plots.utils import (
    Region,
    add_colorbar,
    add_custom_markers,
    add_site_markers,
    compute_boundary_geometry,
    define_flux_label,
    define_map_figsize,
    get_map_bounds,
    get_active_sites_coordinates,
    plot_country_borders,
    print_cbar_label,
    set_flux_limits,
    get_combined_models_dict,
)

logger = logging.getLogger(__name__)


VarType = Literal["prior", "posterior", "diff"]


def prepare_map_data_to_plot(
    ds_all: dict[str, xr.Dataset],
    var: str | list[str],
    sector: str,
    model_labels: dict[str, str],
    plot_combined: bool | list[bool],
    combined_models_dict: dict[str, list[str]] | None,
    dt: int | None = None,
    chop_by: str | list[str] | list[float] | list[list[float]] | None = None,
    resample_uncert_correlation: bool = False,
) -> Tuple[dict[str, xr.Dataset], list[str]]:
    """
    Combine and resample gridded data according to plotting options.

    Args:
        ds_all (dictionary of datasets):
            Dictionary of fluxes xarray datasets.
        var (str | list of str):
            Variable or list of variables to plot.
        sector (str):
            Emissions sector to plot.
        model_labels (dict of str):
            Labels of each dataset.
        plot_combined (bool | list of bool):
            If True, the model is included in combined average result to be plotted. List must be of same size as models, e.g. [False, True, True].
            If a single boolean is provided, the same flag is assumed for all models.
        combined_models_dict (dict of lists):
            Dictionnary defining the different combined models to plot if plot_combined = True. Keys are the name of the combined model.
        dt (int):
            If chop_by = 'year' or 'month', dt is the number of time steps (in chop_by units) to use in the averaging
        chop_by (str or list):
            Time units to perform the average, options for 'year', 'month' and 'season'.
            Alternatively, a list of starting dates or months number can be provided.
        resample_uncert_correlation (bool):
            If True, uncertainties are averaged directly.
            If False, uncertainties are calculated as RMSE-like aggregation.

    Returns:
        ds_to_plot (dictionary of datasets):
            Dictionary of datasets combined and resampled over the specified periods.
        time_labels (list of str):
            Labels for each resampled period (e.g., "2020", "2020/03—2020/05").
    """

    # Prepare dataset with variables to plot
    ds_dict = {m: define_var_plot(ds, var, sector) for m, ds in ds_all.items()}

    ds_to_plot = dict()

    if plot_combined if isinstance(plot_combined, bool) else any(plot_combined):
        combined_models_dict = get_combined_models_dict(
            list(ds_dict.keys()), plot_combined, combined_models_dict
        )

        # Get dictionary of combined datasets
        for group_label, model_list in combined_models_dict.items():
            ds_to_combine = {m: ds for m, ds in ds_dict.items() if m in model_list}
            ds_to_combine = align_map_data(ds_to_combine)
            ds_combined = combine_map_dataset(ds_to_combine)

            ds_combined["combined"].attrs["model_label"] = group_label
            ds_combined = {
                f"combined_{group_label.replace(' ', '_')}": ds_combined["combined"]
            }  # rename key to include group label

            ds_to_plot.update(ds_combined)
    else:
        for m, ds in ds_dict.items():
            ds.attrs["model_label"] = model_labels.get(m, m)
        ds_to_plot = ds_dict

    # Resample over time
    time_labels = {}
    for key, ds in ds_to_plot.items():
        ds_to_plot[key], time_labels[key] = resample_over_period(
            ds, dt, chop_by, resample_uncert_correlation
        )

    if all([v == time_labels[key] for v in time_labels.values()]):
        time_labels = time_labels[key]
    else:
        raise ValueError(
            f"Uncoherent `time_labels` derived : {time_labels}. Most probable reason is difference between start and end dates of the datasets, slicing them to their common period should resolve the issue."
        )

    return ds_to_plot, time_labels


def plot_flux_map(
    ds_all: dict[str, xr.Dataset],
    species: str,
    region: Region = None,
    config_data: dict[str, any] = {},
    model_labels: dict[str, str] = {},
    cmap: str = "viridis",
    cmap_diff: str = "coolwarm",
    c_border: str = "floralwhite",
    c_border_diff: str = "dimgrey",
    add_sites: bool = False,
    add_markers: list[str] | list[list[float]] = None,
    season: str = None,
    set_fluxlim: str | tuple = "auto",
    set_fluxlim_percentile: float = None,
    plot_inversion_grid_flux: bool = False,
    zoom_degree: float = 1,
    only: VarType | list[VarType] | None = None,
    fallback_sites: list[str] | None = None,
    resample_uncert_correlation: bool = False,
    sector: str = "total",
    include_title_and_labels: bool = True,
    site_marker: str = "o",
    city_marker: str = "^",
    marker_color: str | None = None,
    plot_combined: bool | list[bool] = False,
    combined_models_dict: dict[str, list[str]] | None = None,
    shrink_factor: float = 1.0,
    colobar_pad: float = 0.05,
    ylabel: str = None,
) -> plt.Figure:
    """
    Plot posterior and prior fluxes and the difference between them for all models, time averaged.

    Args:
        ds_all (dictionary of datasets):
            Dictionary of fluxes xarray datasets.
        species (str):
            Gas species, e.g. 'ch4'.
        region (str or list):
            Region to plot, e.g. 'FRANCE', 'EUROPE', [lon_min, lon_max, lat_min, lat_max].
        config_data (dict of dict):
            Dictionary of models and species information (read from json file).
        model_labels (list):
            List of model_labels from fluxie.config.
        cmap (str, optional):
            Colour map for flux plots.
        cmap_diff (str, optional):
            Colour map for flux difference plots.
        c_border (str, optional):
            Colour for flux plot country borders.
        c_border_diff (str, optional):
            Colour for flux difference plot country borders.
        add_sites (bool, optional):
            If True, scatters triangles with site locations.
        add_markers (list of str or list of lat/lon, optional):
            List of names of points to plot over larger point sources or lat/lon locations.
            See point_markers_dict for a list of options.
            e.g. ['paris', 'london', [50.,5.]]
        season (string, optional):
            If specified, plot the seasonal mean (only valable for monthly data).
            Options are 'DJF', 'MAM', 'JJA', 'SON'.
        set_fluxlim (str or list/tuple, optional):
            If provided, set the colorbar limits based on the selected options.
            Options are 'auto', a list or tuple with two elements (min, max).
        set_fluxlim_percentile (float, optional):
            If provided, set the percentile to use when setting the colorbar limits with 'auto' option.
        plot_inversion_grid_flux (bool, optional):
            If True, plots fluxes at the spatial resolution of the inversion (using the
            inversion_grid variable). If False, plots fluxes at the spatial resolution
            of the prior.
        zoom_degree (float, optional):
            Value added to the latitude and longitude bounds of the plot.
            Positive values expand the plot area, while negative values zoom in by reducing the bounds.
            Example: `zoom_degree=1` adds 1 degree to the bounds, while `zoom_degree=-1` subtracts 1 degree.
        only (str | list[str], optional):
            Option to plot subset of variables. Options are "posterior", "prior" and "diff".
        fallback_sites (list[str] | None):
            A list of site names to use as a fallback if 'sites' is not found in the datasets.
            If None, the first available 'sites' in the datasets will be used as fallback.
        resample_uncert_correlation (bool, optional):
            If True, uncertainties are averaged directly .
            If False, uncertainties are calculated as RMSE-like aggregation.
        sector (str):
            Emissions sector to plot. Default 'total'.
        include_title_and_labels (bool):
            If False, removes titles, axis labels and extra info from the colour bar.
        site_marker (str):
            Marker for site locations.
        city_marker (str):
            Marker for city locations.
        marker_color (str):
            Marker color.
        plot_combined (bool | list[bool], optional):
            If True, the model is included in combined average result to be plotted. List must be of same size as models, e.g. [False, True, True].
            If a single boolean is provided, the same flag is assumed for all models.
        combined_models_dict (dict, optional):
            Dictionnary defining the different combined models to plot if plot_combined = True. Keys are the name of the combined model.
    Returns:
        fig (figure):
            Three maps, for each model, of the flux prior, the flux posterior and the difference between both.
    """

    # Check for inversion_grid and sector option
    if plot_inversion_grid_flux == True and sector != "total":
        raise ValueError(
            f"Currently, you cannot plot sectors other than 'total' using the inversion_grid variable. "
            + "Set plot_inversion_grid_flux to False to plot other sectors."
        )

    # Determine geographical boundaries
    map_bounds = get_map_bounds(
        region,
        ds_all.values(),
        config_data,
        zoom_degree=zoom_degree,
    )

    # Define variables to plot
    var_prior = f"flux_{sector}_prior"
    var_posterior = f"flux_{sector}_posterior"
    var_diff = "posterior_prior_diff"

    if plot_inversion_grid_flux:
        # var_prior += "_inversion_grid" #NOTE Melo et al.: quick hack to plot prior at the full resolution but posterior at inversion grid
        var_posterior += "_inversion_grid"
        var_diff += "_inversion_grid"

    all_vars = [var_prior, var_posterior, var_diff]
    vars_list = all_vars
    var_fluxlim = var_posterior  # TODO Flux limits based on posterior, is this the right way to do?
    if only:
        # Check input options
        if isinstance(only, str):
            only = [only]
        valid_vars = get_args(VarType)
        for var in only:
            if var not in valid_vars:
                raise ValueError(
                    f"'{var}' is not a valid variable. Options are: {valid_vars}"
                )
        # Get list of variables to plot
        vars_list = [var for v, var in zip(valid_vars, all_vars) if v in only]
        if "posterior" not in only:
            var_fluxlim = var_prior if "prior" in only else var_diff

    # Prepare datasets and resample over the whole time period (season=None) or a given season
    ds_dict, _ = prepare_map_data_to_plot(
        ds_all,
        vars_list,
        sector,
        model_labels,
        plot_combined,
        combined_models_dict,
        chop_by=season,
        resample_uncert_correlation=resample_uncert_correlation,
    )

    # Load country lines and species information
    country_lines = compute_boundary_geometry(map_bounds)
    species_info = config_data.get("species_info", {}).get(species, {})

    # Set flux limits
    fluxlim = set_flux_limits(
        ds_dict,
        var_fluxlim,
        map_bounds,
        option=set_fluxlim,
        custom_percentile=set_fluxlim_percentile,
    )

    # Initialize figure
    n_rows = len(vars_list)
    n_cols = len(ds_dict)
    figsize = define_map_figsize(
        map_bounds, n_rows, n_cols, fixed_value=3 * n_rows, fixed_dimension="height"
    )
    fig, ax = plt.subplots(n_rows, n_cols, figsize=figsize, layout="compressed")

    for col, (model, ds) in enumerate(ds_dict.items()):
        lon, lat = ds.longitude, ds.latitude
        sites_info = (
            get_active_sites_coordinates(ds, config_data, fallback_sites)
            if add_sites
            else ""
        )

        model_axes = ax if n_cols == 1 else (ax[:, col] if n_rows > 1 else ax[col])

        for row, var in enumerate(vars_list):
            ax_i = model_axes if n_rows == 1 else model_axes[row]

            # Determine plot settings
            is_diff = "diff" in var
            cmap_i = cmap_diff if is_diff else cmap
            border_color = c_border_diff if is_diff else c_border
            vlim_i = (-fluxlim[1], fluxlim[1]) if is_diff else fluxlim
            if marker_color is None:
                marker_color = "black" if is_diff else "red"
            extend_i = "both" if is_diff else "max"

            # Plot the data
            im = ax_i.pcolormesh(
                lon,
                lat,
                ds[var],
                cmap=cmap_i,
                vmin=vlim_i[0],
                vmax=vlim_i[1],
                shading="nearest",
            )
            plot_country_borders(
                ax=ax_i, lines=country_lines, border_color=border_color
            )
            ax_i.set_xlim(map_bounds[:2])  # Longitude limits
            ax_i.set_ylim(map_bounds[2:])  # Latitude limits
            ax_i.set_aspect(1)

            # Adjust ticks layout
            if row < n_rows - 1:
                ax_i.set_xticklabels([])
            if col > 0:
                ax_i.set_yticklabels([])

            if not include_title_and_labels:
                ax_i.set_xticks([])
                ax_i.set_yticks([])

            # Add titles
            # Column titles
            if row == 0 and include_title_and_labels:
                ax_i.set_title(ds.attrs["model_label"])
            # Row titles
            if col == 0 and include_title_and_labels:
                # NOTE: quick fix for Fig. S11 and S12 in Melo et al.
                ax_i.set_ylabel(ylabel if ylabel else define_flux_label(var))

            # Add sites and markers if specified
            if add_sites and sites_info:
                add_site_markers(ax_i, sites_info, marker_color, site_marker)
            if add_markers:
                add_custom_markers(
                    ax_i,
                    add_markers,
                    marker_color,
                    config_data["regions_info"],
                    city_marker,
                )

            if include_title_and_labels and (var_diff in vars_list):
                cbar_label_format = ["variable", "species", "units", "time"]
            else:
                cbar_label_format = ["species", "units", "time"]

            # Add colorbar
            if (col == n_cols - 1) and (var_diff in vars_list):
                # only for the last column if one per variable
                colorbar_type = "row"
                target_ax = ax_i
                print_colorbar = True
            elif (col == n_cols - 1) and (row == n_rows - 1):
                # only for the last column and row if global colorbar
                colorbar_type = "figure"
                target_ax = ax
                print_colorbar = True
            else:
                print_colorbar = False

            if print_colorbar:
                cbar_label = print_cbar_label(
                    ds,
                    species_info,
                    var,
                    format=cbar_label_format,
                )  # TODO Here, based on the last iteration. Check if consistent for all models?
                add_colorbar(
                    fig,
                    target_ax,
                    im,
                    extend_i,
                    label=cbar_label,
                    n_cbar=n_rows,
                    idx_cbar=row,
                    colorbar_type=colorbar_type,
                    shrink_factor=shrink_factor,
                    pad=colobar_pad,
                )
    return fig


def plot_flux_map_model_comparison(
    ds_all: dict[xr.Dataset],
    var: str,
    models: list[str],
    species: str,
    region: Region = None,
    config_data: dict = {},
    model_labels: dict[str, str] = {},
    cmap: str = "viridis",
    cmap_diff: str = "coolwarm",
    c_border: str = "floralwhite",
    c_border_diff: str = "dimgrey",
    add_sites: bool = False,
    add_markers: list[str] | list[list[float]] = None,
    season: str = None,
    set_fluxlim: str | tuple = "auto",
    set_fluxlim_percentile: float = None,
    zoom_degree: float = 1,
    fallback_sites: list[str] | None = None,
    resample_uncert_correlation: bool = False,
    sector: str = "total",
    site_marker: str = "o",
    city_marker: str = "^",
    marker_color: str | None = None,
) -> plt.Figure:
    """
    Plot a given flux variable for two models and the difference between them.

    Args:
        ds_all (dictionary of datasets):
            Dictionary of fluxes xarray datasets.
        var (str):
            The name of the flux variable to be plotted and compared across models.
            Example: 'flux_total_posterior'.
        models (list[str]):
            The name of the 2 models to be compared. This should correspond to 2 keys in `ds_all`.
            Example: ['intem_name_edgar', 'elris_name_edgar']
        species (str):
            Gas species, e.g. 'ch4'.
        region (str or list):
            Lat/lon region to plot, options for 'UK', 'FRANCE', 'GERMANY',
            'NWEU','CWEU','EUROPE'.
            A list with [lon_min, lon_max, lat_min, lat_max] can also be provided.
        config_data (dict of dict):
            Dictionary of models and species information (read from json file).
        model_labels (list):
            List of model_labels from fluxie.config.
        cmap (str, optional):
            Colour map for flux plots.
        cmap_diff (str, optional):
            Colour map for flux difference plots.
        c_border (str, optional):
            Colour for flux plot country borders.
        c_border_diff (str, optional):
            Colour for flux difference plot country borders.
        add_sites (bool, optional):
            If True, scatters triangles with site locations.
        add_markers (list of str or list of lat/lon, optional):
            List of names of points to plot over larger point sources or lat/lon locations.
            See point_markers_dict for a list of options.
            e.g. ['paris', 'london', [50.,5.]]
        season (string, optional):
            If specified, plot the seasonal mean (only valable for monthly data).
            Options are 'DJF', 'MAM', 'JJA', 'SON'.
        set_fluxlim (str or list/tuple, optional):
            If provided, set the colorbar limits based on the selected options.
            Options are 'auto', a list or tuple with two elements (min, max).
        set_fluxlim_percentile (float, optional):
            If provided, set the percentile to use when setting the colorbar limits with 'auto' option.
        zoom_degree (float, optional):
            Value added to the latitude and longitude bounds of the plot.
            Positive values expand the plot area, while negative values zoom in by reducing the bounds.
            Example: `zoom_degree=1` adds 1 degree to the bounds, while `zoom_degree=-1` subtracts 1 degree.
        fallback_sites (list[str] | None):
            A list of site names to use as a fallback if 'sites' is not found in the datasets.
            If None, the first available 'sites' in the datasets will be used as fallback.
        resample_uncert_correlation (bool, optional):
            If True, uncertainties are averaged.
            If False, uncertainties are calculated as RMSE-like aggregation.
        sector (str):
            Emissions sector to plot. Default 'total'.
        site_marker (str):
            Marker for site locations.
        city_marker (str):
            Marker for city locations.
        marker_color (str):
            Marker color.
    Returns:
        fig (figure):
            Three maps of a target flux variable of the first and second models and the diffence between both.
    """

    # Check for inversion_grid and sector option
    if "inversion_grid" in var and sector != "total":
        raise ValueError(
            f"Currently, you cannot plot sectors other than 'total' using the inversion_grid variable. "
            + "Choose a non inversion_grid variable to plot other sectors."
        )

    # Models check
    model_names = list(ds_all.keys())
    missing_models = [m for m in models if m not in model_names]
    if missing_models:
        raise ValueError(
            f"Model(s) {', '.join(missing_models)} not found in the dataset."
        )

    if not isinstance(models, list) or len(models) != 2:
        raise ValueError("Models must be a list of exactly two strings.")

    # Determine geographical boundaries
    map_bounds = get_map_bounds(
        region,
        ds_all.values(),
        config_data,
        zoom_degree=zoom_degree,
    )

    # Prepare datasets and resample over the whole time period (season=None) or a given season
    ds_dict = {
        m: define_var_plot(ds, var, sector) for m, ds in ds_all.items() if m in models
    }
    ds_dict = align_map_data(ds_dict)
    ds_dict["diff"] = make_model_diff_ds(ds_dict[models[0]], ds_dict[models[1]])

    for m, ds in ds_dict.items():
        ds_dict[m] = resample_over_period(
            ds, chop_by=season, resample_uncert_correlation=resample_uncert_correlation
        )[0]

    # Load country lines and species information
    country_lines = compute_boundary_geometry(map_bounds)
    species_info = config_data["species_info"][species]

    # Set flux limits
    lim = set_flux_limits(
        ds_dict,
        var,
        map_bounds,
        option=set_fluxlim,
        custom_percentile=set_fluxlim_percentile,
    )

    # Initialize figure
    n_rows = 1
    n_cols = 3
    figsize = define_map_figsize(
        map_bounds, n_rows, n_cols, fixed_value=5 * n_cols, fixed_dimension="width"
    )
    fig, ax = plt.subplots(n_rows, n_cols, figsize=figsize, layout="compressed")
    for col, (model, ds) in enumerate(ds_dict.items()):
        ax_i = ax[col]
        lon, lat = ds.longitude, ds.latitude

        # Determine plot settings
        is_diff = ("diff" in var) or ("diff" in model)
        cmap_i = cmap_diff if is_diff else cmap
        border_color = c_border_diff if is_diff else c_border
        vlim_i = (-lim[1], lim[1]) if is_diff else lim
        if marker_color is None:
            marker_color = "black" if is_diff else "red"
        extend_i = "both" if is_diff else "max"

        # Plot the data
        im = ax_i.pcolormesh(
            lon,
            lat,
            ds[var],
            cmap=cmap_i,
            vmin=vlim_i[0],
            vmax=vlim_i[1],
            shading="nearest",
        )
        plot_country_borders(ax=ax_i, lines=country_lines, border_color=border_color)
        ax_i.set_xlim(map_bounds[:2])  # Longitude limits
        ax_i.set_ylim(map_bounds[2:])  # Latitude limits
        ax_i.set_aspect(1)

        # Adjust ticks layout
        if col > 0:
            ax_i.set_yticklabels([])

        # Add titles
        if model == "diff":
            ax_i.set_title(f"{model_labels[models[0]]} - {model_labels[models[1]]}")
        else:
            ax_i.set_title(model_labels[model])

        # Add sites and markers if specified
        if add_sites:
            try:
                sites_info = get_active_sites_coordinates(
                    ds, config_data, fallback_sites
                )
            except Exception as e:
                raise RuntimeError(
                    "Failed to get active sites coordinates. "
                    "Check that `add_sites_to_flux` is True in `read_model_output` "
                    "or that a `fallback_sites` list is provided in `plot_flux_map`."
                ) from e
            add_site_markers(ax_i, sites_info, marker_color, site_marker)
        if add_markers:
            add_custom_markers(
                ax_i,
                add_markers,
                marker_color,
                config_data["regions_info"],
                city_marker,
            )

        # Add colorbar
        cbar_label = print_cbar_label(
            ds,
            species_info,
            var,
            format=["variable", "species", "units", "time"],
        )  # TODO Here, based on the last iteration. Check if consistent for all models?
        if model == "diff":
            cbar_lines = cbar_label.split("\n")
            cbar_lines[0] += " difference"
            cbar_label = "\n".join(cbar_lines)
        add_colorbar(
            fig,
            ax_i,
            im,
            extend_i,
            cbar_label,
            n_cbar=3,
            idx_cbar=col,
            colorbar_type="column",
        )
    return fig


def plot_flux_map_over_time(
    ds_all: dict[xr.Dataset],
    var: str,
    species: str,
    region: Region = None,
    config_data: dict = {},
    model_labels: dict[str] = {},
    chop_by: str | list[str] | list[float] | list[list[float]] = "year",
    dt: float = 1,
    plot_combined: bool = False,
    cmap: str = "viridis",
    cmap_diff: str = "coolwarm",
    c_border: str = "floralwhite",
    c_border_diff: str = "dimgrey",
    add_sites: bool = False,
    add_markers: list[str] | list[list[float]] = None,
    set_fluxlim: str | tuple = "auto",
    set_fluxlim_percentile: float = None,
    zoom_degree: float = 1,
    fallback_sites: list[str] | None = None,
    resample_uncert_correlation: bool = False,
    sector: str = "total",
    include_title_and_labels: bool = True,
    add_gridlines: bool = False,
    site_marker: str = "o",
    city_marker: str = "^",
    marker_color: str | None = None,
    combined_models_dict: dict[str, list[str]] | None = None,
) -> plt.Figure:
    """
    Plot a given flux variable averaged over specific time intervals, for all models or the model mean.

    Args:
        ds_all (dictionary of datasets):
            Dictionary of fluxes xarray datasets.
        var (str):
            The name of the flux variable to be plotted and compared across models.
            Example: 'flux_total_posterior'.
        species (str):
            Gas species, e.g. 'ch4'.
        region (str or list):
            Region to plot, e.g. 'FRANCE', 'EUROPE', [lon_min, lon_max, lat_min, lat_max].
        config_data (dict of dict):
            Dictionary of models and species information (read from json file).
        model_labels (list):
            List of model_labels from fluxie.config.
        chop_by (str or list):
            Time units to perform the average, options for 'year', 'month' and 'season'.
            Alternatively, a list of starting dates or months number can be provided.
        dt (int):
            If chop_by = 'year' or 'month': dt is the number of time steps (in chop_by units) to use in the averaging.
        plot_combined (bool):
            If True, plots the mean over all models at each time step.
        cmap (str, optional):
            Colour map for flux plots.
        cmap_diff (str, optional):
            Colour map for flux difference plots.
        c_border (str, optional):
            Colour for flux plot country borders.
        c_border_diff (str, optional):
            Colour for flux difference plot country borders.
        add_sites (bool, optional):
            If True, scatters triangles with site locations.
        add_markers (list of str or list of lat/lon, optional):
            List of names of points to plot over larger point sources or lat/lon locations.
            See point_markers_dict for a list of options.
            e.g. ['paris', 'london', [50.,5.]]
        set_fluxlim (str or list/tuple, optional):
            If provided, set the colorbar limits based on the selected options.
            Options are 'auto', a list or tuple with two elements (min, max).
        set_fluxlim_percentile (float, optional):
            If provided, set the percentile to use when setting the colorbar limits with 'auto' option.
        zoom_degree (float, optional):
            Value added to the latitude and longitude bounds of the plot.
            Positive values expand the plot area, while negative values zoom in by reducing the bounds.
            Example: `zoom_degree=1` adds 1 degree to the bounds, while `zoom_degree=-1` subtracts 1 degree.
        fallback_sites (list[str] | None):
            A list of site names to use as a fallback if 'sites' is not found in the datasets.
            If None, the first available 'sites' in the datasets will be used as fallback.
        resample_uncert_correlation (bool, optional):
            If True, uncertainties are averaged directly.
            If False, uncertainties are calculated as RMSE-like aggregation.
        sector (str):
            Emissions sector to plot. Default 'total'.
        site_marker (str):
            Marker for site locations.
        city_marker (str):
            Marker for city locations.
        marker_color (str):
            Marker color.
        combined_models_dict (dict, optional):
            Dictionnary defining the different combined models to plot if plot_combined = True. Keys are the name of the combined model.
    Returns:
        fig (figure):
            A plot of spatial flux of the variable specified in var
            averaged over the number of time steps specified in dt.
    """

    # Check for inversion_grid and sector option
    if "inversion_grid" in var and sector != "total":
        raise ValueError(
            f"Currently, you cannot plot sectors other than 'total' using the inversion_grid variable. "
            + "Choose a non inversion_grid variable to plot other sectors."
        )

    # Determine geographical boundaries
    map_bounds = get_map_bounds(
        region,
        ds_all.values(),
        config_data,
        zoom_degree=zoom_degree,
    )

    # Prepare datasets and resample over given periods
    ds_dict, time_labels = prepare_map_data_to_plot(
        ds_all,
        var,
        sector,
        model_labels,
        plot_combined,
        combined_models_dict,
        dt,
        chop_by,
        resample_uncert_correlation,
    )

    # Load country lines, species and sites information
    country_lines = compute_boundary_geometry(map_bounds)
    species_info = config_data.get("species_info", {}).get(species, {})

    # Set flux limits
    lim = set_flux_limits(
        ds_dict,
        var,
        map_bounds,
        option=set_fluxlim,
        custom_percentile=set_fluxlim_percentile,
    )

    # Determine plot settings
    is_diff = "diff" in var
    cmap = cmap_diff if is_diff else cmap
    border_color = c_border_diff if is_diff else c_border
    if marker_color is None:
        marker_color = "black" if is_diff else "darkblue"
    extend = "both" if is_diff else "max"

    # Initialise figure
    n_rows = len(ds_dict.keys())
    n_cols = len(time_labels)

    is_single_season = chop_by == "season" and n_rows == 1
    if is_single_season:
        fig_rows = 2
        fig_cols = 2
        fixed_value = 7
    else:
        fig_rows = n_rows
        fig_cols = n_cols
        fixed_value = 4 * n_rows

    figsize = define_map_figsize(
        map_bounds,
        fig_rows,
        fig_cols,
        fixed_value=fixed_value,
        fixed_dimension="height",
    )
    fig, ax = plt.subplots(fig_rows, fig_cols, figsize=figsize, layout="compressed")
    ax = ax.flatten() if is_single_season else ax

    for row, (model, ds) in enumerate(ds_dict.items()):
        lon, lat = ds.longitude, ds.latitude

        for col, time_label in enumerate(time_labels):
            if n_rows == 1 and n_cols == 1:
                ax_i = ax
            elif n_rows == 1:
                ax_i = ax[col]
            elif n_cols == 1:
                ax_i = ax[row]
            else:
                ax_i = ax[row, col]

            var_i = ds[var].isel(time=col)

            # Plot the data
            im = ax_i.pcolormesh(
                lon,
                lat,
                var_i,
                cmap=cmap,
                vmin=lim[0],
                vmax=lim[1],
                shading="nearest",
            )
            plot_country_borders(
                ax=ax_i, lines=country_lines, border_color=border_color
            )
            ax_i.set_xlim(map_bounds[:2])  # Longitude limits
            ax_i.set_ylim(map_bounds[2:])  # Latitude limits
            ax_i.set_aspect(1)

            # Adjust ticks layout
            if is_single_season:
                if col in [0, 1] or not include_title_and_labels:
                    ax_i.set_xticklabels([])
                if col in [1, 3] or not include_title_and_labels:
                    ax_i.set_yticklabels([])
            else:
                if row < n_rows - 1 or not include_title_and_labels:
                    ax_i.set_xticklabels([])
                if col > 0 or not include_title_and_labels:
                    ax_i.set_yticklabels([])

            # Add titles
            if row == 0 and include_title_and_labels:
                # Column titles
                ax_i.set_title(time_label)
            if col == 0 and include_title_and_labels:
                # Row titles
                ax_i.set_ylabel(ds.attrs["model_label"])

            # Add sites and markers if specified
            if add_sites:
                try:
                    sites_info = get_active_sites_coordinates(
                        ds.isel(time=[col]), config_data, fallback_sites
                    )
                except Exception as e:
                    raise RuntimeError(
                        "Failed to get active sites coordinates. "
                        "Check that `add_sites_to_flux` is True in `read_model_output` "
                        "or that a `fallback_sites` list is provided in `plot_flux_map`."
                    ) from e
                add_site_markers(ax_i, sites_info, marker_color, site_marker)

            if add_markers:
                add_custom_markers(
                    ax_i,
                    add_markers,
                    marker_color,
                    config_data["regions_info"],
                    city_marker,
                )

            if add_gridlines:
                ax_i.grid(visible=True, which="major", alpha=0.4)

    if include_title_and_labels:
        cbar_label_format = ["variable", "species", "units", "time"]
    else:
        cbar_label_format = ["species", "units", "time"]

    # Add colorbar
    cbar_label = print_cbar_label(
        ds,
        species_info,
        var,
        sector=sector if sector != "total" else "",
        format=cbar_label_format,
    )
    add_colorbar(
        fig,
        ax,
        im,
        extend=extend,
        label=cbar_label,
        n_cbar=1,
        idx_cbar=1,
        colorbar_type="figure",
    )

    return fig


def plot_flux_map_combined_models_comparison(
    ds_all: dict[xr.Dataset],
    group_a_models: list[str],
    group_b_models: list[str],
    var: str,
    species: str,
    region: Region = None,
    config_data: dict = {},
    group_a_label: str = None,
    group_b_label: str = None,
    cmap: str = "viridis",
    cmap_diff: str = "coolwarm",
    c_border: str = "floralwhite",
    c_border_diff: str = "dimgrey",
    add_sites: bool = False,
    add_markers: list[str] | list[list[float]] = None,
    season: str = None,
    set_fluxlim: str | tuple = "auto",
    set_fluxlim_percentile: float = None,
    zoom_degree: float = 1,
    fallback_sites: list[str] | None = None,
    resample_uncert_correlation: bool = False,
    sector: str = "total",
    site_marker: str = "o",
    city_marker: str = "^",
    marker_color: str | None = None,
) -> plt.Figure:
    """
    Plot a given flux variable for two groups of combined models and the difference between them.

    Args:
        ds_all (dictionary of datasets):
            Dictionary of fluxes xarray datasets.
        group_a_models (list[str]):
            List of model names to be combined for the first group.
        group_b_models (list[str]):
            List of model names to be combined for the second group.
        var (str):
            The name of the flux variable to be plotted and compared across models.
            Example: 'flux_total_posterior'.
        species (str):
            Gas species, e.g. 'ch4'.
        region (str or list):
            Lat/lon region to plot, options for 'UK', 'FRANCE', 'GERMANY',
            'NWEU','CWEU','EUROPE'.
            A list with [lon_min, lon_max, lat_min, lat_max] can also be provided.
        config_data (dict of dict):
            Dictionary of models and species information (read from json file).
        group_a_label: str,
            Label for the first group of combined models.
        group_b_label: str,
            Label for the second group of combined models.
        cmap (str, optional):
            Colour map for flux plots.
        cmap_diff (str, optional):
            Colour map for flux difference plots.
        c_border (str, optional):
            Colour for flux plot country borders.
        c_border_diff (str, optional):
            Colour for flux difference plot country borders.
        add_sites (bool, optional):
            If True, scatters triangles with site locations.
        add_markers (list of str or list of lat/lon, optional):
            List of names of points to plot over larger point sources or lat/lon locations.
            See point_markers_dict for a list of options.
            e.g. ['paris', 'london', [50.,5.]]
        season (string, optional):
            If specified, plot the seasonal mean (only valable for monthly data).
            Options are 'DJF', 'MAM', 'JJA', 'SON'.
        set_fluxlim (str or list/tuple, optional):
            If provided, set the colorbar limits based on the selected options.
            Options are 'auto', a list or tuple with two elements (min, max).
        set_fluxlim_percentile (float, optional):
            If provided, set the percentile to use when setting the colorbar limits with 'auto' option.
        zoom_degree (float, optional):
            Value added to the latitude and longitude bounds of the plot.
            Positive values expand the plot area, while negative values zoom in by reducing the bounds.
            Example: `zoom_degree=1` adds 1 degree to the bounds, while `zoom_degree=-1` subtracts 1 degree.
        fallback_sites (list[str] | None):
            A list of site names to use as a fallback if 'sites' is not found in the datasets.
            If None, the first available 'sites' in the datasets will be used as fallback.
        resample_uncert_correlation (bool, optional):
            If True, uncertainties are averaged.
            If False, uncertainties are calculated as RMSE-like aggregation.
        sector (str):
            Emissions sector to plot. Default 'total'.
        site_marker (str):
            Marker for site locations.
        city_marker (str):
            Marker for city locations.
        marker_color (str):
            Marker color.
    Returns:
        fig (figure):
            Three maps of a target flux variable of the first and second groups of combined models and the diffence between both.
    """

    # Check for inversion_grid and sector option
    if "inversion_grid" in var and sector != "total":
        raise ValueError(
            f"Currently, you cannot plot sectors other than 'total' using the inversion_grid variable. "
            + "Choose a non inversion_grid variable to plot other sectors."
        )

    # Determine geographical boundaries
    map_bounds = get_map_bounds(
        region,
        ds_all.values(),
        config_data,
        zoom_degree=zoom_degree,
    )

    # Prepare datasets
    ds_dict = {m: define_var_plot(ds, var, sector) for m, ds in ds_all.items()}
    ds_dict = align_map_data(ds_dict)

    # Combine models from group_a and group_b and keep only 'combined' variable
    ds_group_a = combine_map_dataset({k: ds_dict[k] for k in group_a_models})
    ds_group_b = combine_map_dataset({k: ds_dict[k] for k in group_b_models})

    ds_comparison = {}
    ds_comparison["group_a"] = ds_group_a["combined"]
    ds_comparison["group_b"] = ds_group_b["combined"]
    ds_comparison["diff"] = make_model_diff_ds(
        ds_comparison["group_a"], ds_comparison["group_b"]
    )

    # Resample over the whole time period (season=None) or a given season
    for m, ds in ds_comparison.items():
        ds_comparison[m] = resample_over_period(
            ds, chop_by=season, resample_uncert_correlation=resample_uncert_correlation
        )[0]

    # Define group labels
    group_a_label = group_a_label or "\n".join(group_a_models)
    group_b_label = group_b_label or "\n".join(group_b_models)
    separator = "\n-\n" if ("\n" in group_a_label or "\n" in group_b_label) else " - "
    diff_label = f"{group_a_label}{separator}{group_b_label}"

    labels = {
        "group_a": group_a_label,
        "group_b": group_b_label,
        "diff": diff_label,
    }

    # Load country lines, species and sites information
    country_lines = compute_boundary_geometry(map_bounds)
    species_info = config_data.get("species_info", {}).get(species, {})

    # Set flux limits
    lim = set_flux_limits(
        ds_comparison,
        var,
        map_bounds,
        option=set_fluxlim,
        custom_percentile=set_fluxlim_percentile,
    )

    # Initialise figure
    n_rows = 1
    n_cols = 3
    figsize = define_map_figsize(
        map_bounds, n_rows, n_cols, fixed_value=5 * n_cols, fixed_dimension="width"
    )

    fig, ax = plt.subplots(n_rows, n_cols, figsize=figsize, layout="compressed")
    for col, (model, ds) in enumerate(ds_comparison.items()):
        ax_i = ax[col]
        lon, lat = ds.longitude, ds.latitude

        # Determine plot settings
        is_diff = ("diff" in var) or ("diff" in model)
        cmap_i = cmap_diff if is_diff else cmap
        border_color = c_border_diff if is_diff else c_border
        vlim_i = (-lim[1], lim[1]) if is_diff else lim
        if marker_color is None:
            marker_color = "black" if is_diff else "red"
        extend_i = "both" if is_diff else "max"

        # Plot the data
        im = ax_i.pcolormesh(
            lon,
            lat,
            ds[var],
            cmap=cmap_i,
            vmin=vlim_i[0],
            vmax=vlim_i[1],
            shading="nearest",
        )
        plot_country_borders(ax=ax_i, lines=country_lines, border_color=border_color)
        ax_i.set_xlim(map_bounds[:2])  # Longitude limits
        ax_i.set_ylim(map_bounds[2:])  # Latitude limits
        ax_i.set_aspect(1)

        # Adjust ticks layout
        if col > 0:
            ax_i.set_yticklabels([])

        # Add titles
        ax_i.set_title(labels[model])

        # Add sites and markers if specified
        if add_sites:
            try:
                sites_info = get_active_sites_coordinates(
                    ds, config_data, fallback_sites
                )
            except Exception as e:
                raise RuntimeError(
                    "Failed to get active sites coordinates. "
                    "Check that `add_sites_to_flux` is True in `read_model_output` "
                    "or that a `fallback_sites` list is provided in `plot_flux_map`."
                ) from e
            add_site_markers(ax_i, sites_info, marker_color, site_marker)
        if add_markers:
            add_custom_markers(
                ax_i,
                add_markers,
                marker_color,
                config_data["regions_info"],
                city_marker,
            )

        # Add colorbar
        cbar_label = print_cbar_label(
            ds,
            species_info,
            var,
            format=["variable", "species", "units", "time"],
        )  # TODO Here, based on the last iteration. Check if consistent for all models?
        if model == "diff":
            cbar_lines = cbar_label.split("\n")
            cbar_lines[0] += " difference"
            cbar_label = "\n".join(cbar_lines)
        add_colorbar(
            fig,
            ax_i,
            im,
            extend_i,
            cbar_label,
            n_cbar=3,
            idx_cbar=col,
            colorbar_type="column",
        )
    return fig


def plot_flux_map_period_comparison(
    ds_all: dict[xr.Dataset],
    var: str,
    species: str,
    start_dates: list[str],
    end_dates: list[str],
    region: Region = None,
    config_data: dict = {},
    model_labels: dict[str] = {},
    plot_combined: bool = False,
    cmap: str = "viridis",
    cmap_diff: str = "coolwarm",
    c_border: str = "floralwhite",
    c_border_diff: str = "dimgrey",
    add_sites: bool = False,
    add_markers: list[str] | list[list[float]] = None,
    set_fluxlim: str | tuple = "auto",
    set_fluxlim_percentile: float = None,
    zoom_degree: float = 1,
    fallback_sites: list[str] | None = None,
    resample_uncert_correlation: bool = False,
    sector: str = "total",
    site_marker: str = "o",
    city_marker: str = "^",
    marker_color: str | None = None,
) -> plt.Figure:
    """
    Plot a given flux variable averaged over two time periods and the difference, for all models or the model mean.
    Args:
        ds_all (dictionary of datasets):
            Dictionary of fluxes xarray datasets.
        var (str):
            The name of the flux variable to be plotted and compared across models.
            Example: 'flux_total_posterior'.
        species (str):
            Gas species, e.g. 'ch4'.
        start_dates (list[str]):
            List of starting dates for the two periods to compare (format: 'YYYY-MM-DD').
        end_dates (list[str]):
            List of ending dates for the two periods to compare (format: 'YYYY-MM-DD').
        region (str or list):
            Region to plot, e.g. 'FRANCE', 'EUROPE', [lon_min, lon_max, lat_min, lat_max].
        config_data (dict of dict):
            Dictionary of models and species information (read from json file).
        model_labels (list):
            List of model_labels from fluxie.config.
        chop_by (str or list):
            Time units to perform the average, options for 'year', 'month' and 'season'.
            Alternatively, a list of starting dates or months number can be provided.
        dt (int):
            If chop_by = 'year' or 'month': dt is the number of time steps (in chop_by units) to use in the averaging.
        plot_combined (bool):
            If True, plots the mean over all models at each time step.
        cmap (str, optional):
            Colour map for flux plots.
        cmap_diff (str, optional):
            Colour map for flux difference plots.
        c_border (str, optional):
            Colour for flux plot country borders.
        c_border_diff (str, optional):
            Colour for flux difference plot country borders.
        add_sites (bool, optional):
            If True, scatters triangles with site locations.
        add_markers (list of str or list of lat/lon, optional):
            List of names of points to plot over larger point sources or lat/lon locations.
            See point_markers_dict for a list of options.
            e.g. ['paris', 'london', [50.,5.]]
        set_fluxlim (str or list/tuple, optional):
            If provided, set the colorbar limits based on the selected options.
            Options are 'auto', a list or tuple with two elements (min, max).
        set_fluxlim_percentile (float, optional):
            If provided, set the percentile to use when setting the colorbar limits with 'auto' option.
        zoom_degree (float, optional):
            Value added to the latitude and longitude bounds of the plot.
            Positive values expand the plot area, while negative values zoom in by reducing the bounds.
            Example: `zoom_degree=1` adds 1 degree to the bounds, while `zoom_degree=-1` subtracts 1 degree.
        fallback_sites (list[str] | None):
            A list of site names to use as a fallback if 'sites' is not found in the datasets.
            If None, the first available 'sites' in the datasets will be used as fallback.
        resample_uncert_correlation (bool, optional):
            If True, uncertainties are averaged directly.
            If False, uncertainties are calculated as RMSE-like aggregation.
        sector (str):
            Emissions sector to plot. Default 'total'.
        site_marker (str):
            Marker used for site locations.
        city_marker (str):
            Marker used for city locations.
        marker_color (str):
            Marker color.
    Returns:
        fig (figure):
            A plot of spatial flux of the variable specified in var
            averaged over the number of time steps specified in dt.
    """

    # Check for inversion_grid and sector option
    if "inversion_grid" in var and sector != "total":
        raise ValueError(
            f"Currently, you cannot plot sectors other than 'total' using the inversion_grid variable. "
            + "Choose a non inversion_grid variable to plot other sectors."
        )

    # Determine geographical boundaries
    map_bounds = get_map_bounds(
        region,
        ds_all.values(),
        config_data,
        zoom_degree=zoom_degree,
    )

    # Prepare datasets and resample over given periods
    ds_dict = {m: define_var_plot(ds, var, sector) for m, ds in ds_all.items()}

    if plot_combined:
        ds_dict = align_map_data(ds_dict)
        ds_dict = combine_map_dataset(ds_dict)

    time_labels = {}
    for key, ds in ds_dict.items():
        ds_dict[key], time_labels[key] = resample_over_period(
            ds,
            chop_by=(start_dates, end_dates),
            resample_uncert_correlation=resample_uncert_correlation,
        )

    if all([v == time_labels[key] for v in time_labels.values()]):
        time_labels = time_labels[key]
    else:
        raise ValueError(
            f"Uncoherent `time_labels` derived : {time_labels}. Most probable reason is difference between start and end dates of the datasets, slicing them to their common period should resolve the issue."
        )

    # Load country lines, species and sites information
    country_lines = compute_boundary_geometry(map_bounds)
    species_info = config_data.get("species_info", {}).get(species, {})

    # Set flux limits
    lim = set_flux_limits(
        ds_dict,
        var,
        map_bounds,
        option=set_fluxlim,
        custom_percentile=set_fluxlim_percentile,
    )

    # Initialise figure
    n_rows = len(ds_dict.keys())
    n_cols = 3  # Two periods + difference

    figsize = define_map_figsize(
        map_bounds, n_rows, n_cols, fixed_value=5 * n_cols, fixed_dimension="width"
    )

    fig, ax = plt.subplots(n_rows, n_cols, figsize=figsize, layout="compressed")

    for row, (model, ds) in enumerate(ds_dict.items()):
        lon, lat = ds.longitude, ds.latitude

        for col in range(n_cols):
            if n_rows == 1 and n_cols == 1:
                ax_i = ax
            elif n_rows == 1:
                ax_i = ax[col]
            elif n_cols == 1:
                ax_i = ax[row]
            else:
                ax_i = ax[row, col]

            if col < 2:
                var_i = ds[var].isel(time=col)
            else:
                var_i = ds[var].isel(time=1) - ds[var].isel(time=0)

            # Determine plot settings
            is_diff = ("diff" in var) or (col == 2)
            cmap_i = cmap_diff if is_diff else cmap
            border_color = c_border_diff if is_diff else c_border
            vlim_i = (-lim[1], lim[1]) if is_diff else lim
            if marker_color is None:
                marker_color = "black" if is_diff else "magenta"
            extend_i = "both" if is_diff else "max"

            # Plot the data
            im = ax_i.pcolormesh(
                lon,
                lat,
                var_i,
                cmap=cmap_i,
                vmin=vlim_i[0],
                vmax=vlim_i[1],
                shading="nearest",
            )
            plot_country_borders(
                ax=ax_i, lines=country_lines, border_color=border_color
            )
            ax_i.set_xlim(map_bounds[:2])  # Longitude limits
            ax_i.set_ylim(map_bounds[2:])  # Latitude limits
            ax_i.set_aspect(1)

            # Adjust ticks layout
            if row < n_rows - 1:
                ax_i.set_xticklabels([])
            if col > 0:
                ax_i.set_yticklabels([])

            # Add titles
            if row == 0:
                # Column titles
                if col < 2:
                    ax_i.set_title(time_labels[col])

            if col == 0 and not plot_combined:
                # Row titles
                ax_i.set_ylabel(model_labels.get(model, model))

            # Add sites and markers if specified
            if add_sites:
                try:
                    if col < 2:
                        sites_info = get_active_sites_coordinates(
                            ds.isel(time=[col]), config_data, fallback_sites
                        )
                    else:
                        sites_info = get_active_sites_coordinates(
                            ds.isel(time=[0, 1]), config_data, fallback_sites
                        )
                except Exception as e:
                    raise RuntimeError(
                        "Failed to get active sites coordinates. "
                        "Check that `add_sites_to_flux` is True in `read_model_output` "
                        "or that a `fallback_sites` list is provided in `plot_flux_map`."
                    ) from e
                add_site_markers(ax_i, sites_info, marker_color, site_marker)

            if add_markers:
                add_custom_markers(
                    ax_i,
                    add_markers,
                    marker_color,
                    config_data["regions_info"],
                    city_marker,
                )

            # Add colorbar
            cbar_label = print_cbar_label(
                ds,
                species_info,
                var,
                format=["species", "units"],
            )
            add_colorbar(
                fig,
                ax_i,
                im,
                extend=extend_i,
                label=cbar_label,
                n_cbar=3,
                idx_cbar=col,
                colorbar_type="column",
            )

    return fig
