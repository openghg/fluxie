import logging
from pathlib import Path
import pytest
import fluxie
from fluxie.config import set_print_settings
from fluxie.config import set_model_colors
from fluxie.config import set_model_labels
from fluxie.io import read_config_files, read_model_output, read_flux_total_fgases
from fluxie.operators.mf import stats_mf
from fluxie.operators.select import slice_flux, slice_mf
from fluxie.plots.flux_map import (
    plot_flux_map,
    plot_flux_map_model_comparison,
    plot_flux_map_over_time,
    plot_flux_map_combined_models_comparison,
    plot_flux_map_period_comparison,
)
from fluxie.plots.flux_timeseries import (
    plot_all_species_stacked_bar,
    plot_country_flux,
    plot_country_sector_flux_bar,
)
from fluxie.plots.mf_timeseries import (
    plot_mf_timeseries,
    plot_sites_timeseries,
    plot_sites_list_mf,
)
from fluxie.operators.mf import compute_mf_difference
from fluxie.plots.mf_stats import plot_stats_mf, plot_taylor_diagram
from fluxie.test_utils import data_dir
from fluxie.operators.flux_scale_by_sector_proportions import (
    scale_by_sector_proportions,
)

config_data = read_config_files()
annotate_coords = set_print_settings()

species = "hfc134a"  # options for individual species, or 'all_hfc' or 'all_pfc'
models = [
    "InTEM_NAME_EUROPE_EDGAR_old_format",
    "ELRIS_NAME_EUROPE_EDGAR_old_format",
    "RHIME_NAME_EUROPE_EDGAR_old_format",
]
regions = ["GERMANY", "UK", "BENELUX", "NW_EU2"]
period = "yearly"  # use to override standard inversion periods, must be a list the same length as models, e.g. ['monthly','yearly']
country_flux_units_print = "Gg yr-1"
start_date = "2018-01-01"  # inclusive. Option to set as list of dates, e.g. ['2018-01-01','2019-01-01'] which is required for total fgases if one model is missing obs for a year
end_date = "2024-01-01"  # not inclusive. Option to set as list of dates, e.g. ['2023-01-01','2022-01-01'] which is required for total fgases if one model is missing obs for a year
get_labels_from_file = False

ds_all_flux_scaled = {}
ds_all_flux_with_sites_scaled = {}

if "all" in species:
    ds_all_flux_scaled = read_flux_total_fgases(
        data_dir,
        species,
        models,
        config_data,
        regions,
        start_date,
        end_date,
        period=period,
    )
else:
    ds_all_flux = read_model_output(
        data_dir, "flux", species, models, config_data, period=period
    )
    ds_all_flux_with_sites = read_model_output(
        data_dir,
        "flux",
        species,
        models,
        config_data,
        period=period,
        add_sites_to_flux=True,
    )

    for m in models:
        ds_all_flux_scaled[m] = slice_flux(
            {m: ds_all_flux[m]},
            config_data,
            start_date,
            end_date,
            species=species,
            country_flux_units_print=country_flux_units_print,
        )[m]

        ds_all_flux_with_sites_scaled[m] = slice_flux(
            {m: ds_all_flux_with_sites[m]},
            config_data,
            start_date,
            end_date,
            species=species,
            country_flux_units_print=country_flux_units_print,
        )[m]


site = "MHD"
multiple_sites = ["MHD", "TAC"]
baseline_site = None
mf_units_print = "ppt"
ds_all_mf = read_model_output(
    data_dir,
    file_type="concentration",
    species=species,
    models=models,
    config_data=config_data,
    period=period,
)

ds_all_mf_sliced = slice_mf(
    ds_all_mf.copy(),
    start_date,
    end_date,
    site,
    baseline_site=baseline_site,
    data_dir=data_dir,
    mf_units_print=mf_units_print,
)

ds_all_mf_sliced_multiple_sites = slice_mf(
    ds_all_mf.copy(),
    start_date,
    end_date,
    multiple_sites,
    baseline_site=baseline_site,
    data_dir=data_dir,
    mf_units_print=mf_units_print,
)

model_colors = set_model_colors(models)
model_labels = set_model_labels(models, config_data, get_labels_from_file)

kwargs_general_flux_map = {
    "region": "UK",
    "cmap": "viridis",
    "cmap_diff": "coolwarm",
    "c_border": "floralwhite",
    "add_sites": True,
    "add_markers": ["paris", "london"],
    "set_fluxlim": "auto",
    "set_fluxlim_percentile": None,
}
season = None
plot_inversion_grid_flux = False

stats_to_plot = ["pearson", "bias", "crmse"]
what_to_compare = "posterior_above_BC"
taylor_stats2include = ["prior", "posterior"]
stats_ylim = {"pearson": [0, 1], "bias": [-1.5, 0.5], "crmse": [0, 1.5]}


def test_country_flux_default():
    """Test country flux with default settings."""

    plot_country_flux(ds_all_flux_scaled, species)


def test_country_flux_with_inventory_raises_no_datadir():
    """Test that ValueError is raised if plot_inventory=True and data_dir is not provided."""
    with pytest.raises(
        ValueError, match="data_dir must be provided to plot inventory data."
    ):
        plot_country_flux(
            ds_all_flux_scaled,
            species,
            plot_inventory=True,
        )


def test_country_flux_with_inventory_but_no_data_present(caplog):
    """Test country flux plotting with inventory data."""

    with caplog.at_level(logging.WARNING):

        plot_country_flux(
            ds_all_flux_scaled,
            species,
            data_dir=data_dir,
            plot_inventory=True,
            inventory_years=None,
        )

    assert "Missing inventory data for" in caplog.text


def test_country_flux_with_inventory():
    """Test country flux plotting with inventory data."""

    plot_country_flux(
        ds_all_flux_scaled,
        species,
        data_dir=data_dir / "sector_flux",
        plot_inventory=True,
        inventory_years=None,
    )


def test_flux_timeseries():
    kwargs = dict(
        data_dir=data_dir,
        plot_inventory=False,
        inventory_years=None,
        fix_y_axes=False,
        add_prior=True,
        add_prior_unc=False,
        set_global_leg=True,
        country_codes_as_titles=False,
        plot_separate=True,
        plot_combined=False,
        resample=None,
        resample_uncert_correlation=False,
        plot_resample_and_original=False,
        annex_mode=False,
        rolling_mean=False,
    )

    plot_country_flux(
        ds_all_flux_scaled,
        species,
        regions,
        config_data,
        model_colors,
        model_labels,
        start_date,
        end_date,
        **kwargs,
    )


def test_flux_timeseries_combined_unc():
    kwargs = dict(
        data_dir=data_dir,
        plot_inventory=False,
        inventory_years=None,
        fix_y_axes=False,
        add_prior=True,
        add_prior_unc=False,
        set_global_leg=True,
        country_codes_as_titles=False,
        plot_separate=True,
        plot_separate_unc=False,
        plot_combined=True,
        plot_combined_unc=True,
        resample=None,
        resample_uncert_correlation=False,
        plot_resample_and_original=False,
        annex_mode=False,
        rolling_mean=False,
    )

    plot_country_flux(
        ds_all_flux_scaled,
        species,
        regions,
        config_data,
        model_colors,
        model_labels,
        start_date,
        end_date,
        **kwargs,
    )


def test_flux_timeseries_multi_combined():
    combined_models_dict = {
        "All Mean": models,
        "Partial Mean": models[0:2],
    }

    kwargs = dict(
        data_dir=data_dir,
        plot_inventory=False,
        inventory_years=None,
        fix_y_axes=False,
        add_prior=True,
        add_prior_unc=False,
        set_global_leg=True,
        country_codes_as_titles=False,
        plot_separate=True,
        plot_separate_unc=False,
        plot_combined=True,
        plot_combined_unc=True,
        resample=None,
        resample_uncert_correlation=False,
        plot_resample_and_original=False,
        annex_mode=False,
        rolling_mean=False,
        combined_models_dict=combined_models_dict,
    )

    plot_country_flux(
        ds_all_flux_scaled,
        species,
        regions,
        config_data,
        model_colors,
        model_labels,
        start_date,
        end_date,
        **kwargs,
    )


def test_mf_timeseries():

    fig = plot_sites_timeseries(
        ds_all_mf,
        "mf_posterior",
        species,
        start_date,
        end_date,
        model_colors,
        model_labels,
        config_data,
    )


def test_sites_timeseries_minimal_args():

    fig = plot_sites_timeseries(ds_all_mf, "mf_posterior")


def test_obs_modelled_separate():
    fig = plot_mf_timeseries(
        ds_all_mf_sliced,
        species,
        site,
        model_colors,
        model_labels,
        config_data,
        annotate_coords,
        plot_type="separate",
        include={"mf_observed": None, "mf_posterior": "percentile_mf_posterior"},
        diff_include=["mf_posterior"],
        y_lim=None,
    )


def test_obs_modelled_aggreg_month():
    fig = plot_mf_timeseries(
        ds_all_mf_sliced,
        species,
        site,
        model_colors,
        model_labels,
        config_data,
        annotate_coords,
        plot_type="separate",
        include={
            "mf_observed": None,
            "mf_posterior": None,
            "posterior_above_BC": None,
            "observed_posterior_diff": None,
        },
        y_lim=None,
        aggreg_month=True,
    )


def test_mf_timeseries_no_hist():
    fig = plot_mf_timeseries(
        ds_all_mf_sliced,
        species,
        site,
        model_colors,
        model_labels,
        config_data,
        annotate_coords,
        histogram_type="none",
        plot_type="separate",
        include={"mf_observed": None, "mf_posterior": "percentile_mf_posterior"},
        diff_include=["mf_posterior"],
        y_lim=None,
    )


def test_mf_timeseries_bad_uncertainty_var():
    with pytest.raises(KeyError):
        fig = plot_mf_timeseries(
            ds_all_mf_sliced,
            species,
            site,
            model_colors,
            model_labels,
            config_data,
            annotate_coords,
            include={"mf_observed": None, "mf_posterior": "invalid_mf_posterior"},
            diff_include=["mf_posterior"],
            y_lim=None,
        )


def test_obs_modelled_together():

    fig = plot_mf_timeseries(
        ds_all_mf_sliced,
        species,
        site,
        model_colors,
        model_labels,
        config_data,
        annotate_coords,
        plot_type="together",
        include={"mf_posterior": "percentile_mf_posterior"},
        diff_include=["mf_posterior"],
        y_lim=None,
    )


def test_mole_fraction_diff():

    ds_diff = compute_mf_difference(ds_all_mf_sliced.copy(), models[:2])

    fig = plot_mf_timeseries(
        ds_diff,
        species,
        site,
        model_colors,
        model_labels,
        config_data,
        annotate_coords,
        plot_type="diff",
        include={"mf_observed": None},
        diff_include=None,
        y_lim=None,
    )


def test_plot_sites_list_mf():

    fig = plot_sites_list_mf(ds_all_mf_sliced_multiple_sites)


def test_mf_timeseries_multiple_site_axes():
    aggreg_month = False
    fig = plot_sites_list_mf(
        ds_all_mf_sliced_multiple_sites,
        multiple_sites,
        species,
        {"mf_observed": None, "mf_posterior": "percentile_mf_posterior"},
        model_labels,
        model_colors,
        aggreg_month,
        config_data,
        "sites",
        unc_type="FillBetween",
    )


def test_mf_timeseries_multiple_model_axes():
    aggreg_month = False
    fig = plot_sites_list_mf(
        ds_all_mf_sliced_multiple_sites,
        multiple_sites,
        species,
        {"mf_observed": None, "mf_posterior": "percentile_mf_posterior"},
        model_labels,
        model_colors,
        aggreg_month,
        config_data,
        "models",
        unc_type="FillBetween",
    )


def test_plot_stats():
    ds_all_allsites = slice_mf(
        ds_all_mf.copy(),
        start_date,
        end_date,
        site=None,
        baseline_site=baseline_site,
        data_dir=data_dir,
        mf_units_print=mf_units_print,
    )

    stats = stats_mf(ds_all_allsites, stats_type=what_to_compare)

    fig = plot_stats_mf(
        stats=stats,
        stats_to_plot=stats_to_plot,
        species=species,
        model_colors=model_colors,
        model_labels=model_labels,
        config_data=config_data,
        mf_units_print=mf_units_print,
        stats_type=what_to_compare,
        stats_ylim=stats_ylim,
        start_date=start_date,
        end_date=end_date,
    )


def test_plot_taylor_diagram():
    ds_all_allsites = slice_mf(
        ds_all_mf.copy(),
        start_date,
        end_date,
        site=None,
        baseline_site=baseline_site,
        data_dir=data_dir,
        mf_units_print=mf_units_print,
    )

    stats = {}
    for stat in taylor_stats2include:
        stats[stat] = stats_mf(ds_all_allsites, stats_type=stat)

    fig = plot_taylor_diagram(
        stats=stats,
        model_colors=model_colors,
        model_labels=model_labels,
        include=taylor_stats2include,
    )


def test_plot_flux_map():

    fig = plot_flux_map(
        ds_all=ds_all_flux_with_sites_scaled,
        species=species,
        config_data=config_data,
        model_labels=model_labels,
        season=season,
        plot_inversion_grid_flux=plot_inversion_grid_flux,
        **kwargs_general_flux_map,
    )


def test_plot_flux_map_model_comparison():

    var = "flux_total_posterior"
    models_comparison = [models[0], models[2]]

    fig = plot_flux_map_model_comparison(
        ds_all=ds_all_flux_with_sites_scaled,
        var=var,
        models=models_comparison,
        species=species,
        config_data=config_data,
        model_labels=model_labels,
        season=season,
        **kwargs_general_flux_map,
    )


def test_plot_flux_map_over_time():

    var = "flux_total_posterior"
    plot_combined = True
    chop_by = "year"
    dt = 2

    fig = plot_flux_map_over_time(
        ds_all=ds_all_flux_with_sites_scaled,
        var=var,
        species=species,
        config_data=config_data,
        model_labels=model_labels,
        chop_by=chop_by,
        dt=dt,
        plot_combined=plot_combined,
        **kwargs_general_flux_map,
    )


def test_plot_country_sector_flux_bar():

    species = "ch4"  # options for individual species, or 'all_hfc' or 'all_pfc'
    models = [
        "InTEM_NAME_EUROPE_EDGAR_old_format",
        "ELRIS_NAME_EUROPE_EDGAR_old_format",
        "RHIME_NAME_EUROPE_EDGAR_old_format",
    ]
    regions = ["GERMANY", "UK", "BENELUX", "NW_EU2"]
    period = "monthly"  # use to override standard inversion periods, must be a list the same length as models, e.g. ['monthly','yearly']
    country_flux_units_print = "Gg yr-1"
    start_date = "2022-01-01"  # inclusive. Option to set as list of dates, e.g. ['2018-01-01','2019-01-01'] which is required for total fgases if one model is missing obs for a year
    end_date = "2024-01-01"  # not inclusive. Option to set as list of dates, e.g. ['2023-01-01','2022-01-01'] which is required for total fgases if one model is missing obs for a year
    get_labels_from_file = False
    sector_file = "EUROPE_EDGAR"
    create_region_sector_totals = True  # if True, uses country_fraction variable to sum spatial sector fluxes to region sector fluxes

    ds_all_flux_scaled = {}

    ds_all_flux = read_model_output(
        data_dir, "flux", species, models, config_data, period=period
    )

    for m in models:
        ds_all_flux_scaled[m] = slice_flux(
            {m: ds_all_flux[m]},
            config_data,
            start_date,
            end_date,
            species=species,
            country_flux_units_print=country_flux_units_print,
        )[m]

    ds_all_flux_scaled = scale_by_sector_proportions(
        data_dir=data_dir,
        ds_all=ds_all_flux_scaled,
        species=species,
        country_flux_units_print=country_flux_units_print,
        config_data=config_data,
        regions=regions,
        sector_file=sector_file,
        create_region_sector_totals=create_region_sector_totals,
        cell_area_test_file=True,
    )

    fig = plot_country_sector_flux_bar(
        ds_all_flux_scaled,
        species,
        regions[1],
        config_data,
        model_colors,
        model_labels,
        plot_inventory_or_prior="prior",
        inventory_years=None,
        inventory_filename="UNFCCC_inventory",
        sectors=["agriculture", "waste", "energy", "industry"],
    )


def test_plot_flux_map_combined_models_comparison():

    var = "flux_total_posterior"
    group_a = [models[0], models[1]]
    group_b = [models[2]]

    fig = plot_flux_map_combined_models_comparison(
        ds_all=ds_all_flux_with_sites_scaled,
        var=var,
        group_a_models=group_a,
        group_b_models=group_b,
        species=species,
        config_data=config_data,
        season=season,
        **kwargs_general_flux_map,
    )


def test_plot_flux_map_period_comparison():

    var = "flux_total_posterior"

    start_dates = ["2018-01-01", "2020-01-01"]
    end_dates = ["2021-01-01", "2024-01-01"]

    fig = plot_flux_map_period_comparison(
        ds_all=ds_all_flux_with_sites_scaled,
        var=var,
        species=species,
        start_dates=start_dates,
        end_dates=end_dates,
        config_data=config_data,
        model_labels=model_labels,
        **kwargs_general_flux_map,
    )


def test_plot_flux_map_2vars_only():

    fig = plot_flux_map(
        ds_all=ds_all_flux_with_sites_scaled,
        species=species,
        config_data=config_data,
        model_labels=model_labels,
        season=season,
        plot_inversion_grid_flux=plot_inversion_grid_flux,
        only=["prior", "posterior"],
        **kwargs_general_flux_map,
    )


def test_plot_flux_map_combined_models_bool():

    fig = plot_flux_map(
        ds_all=ds_all_flux_with_sites_scaled,
        species=species,
        config_data=config_data,
        model_labels=model_labels,
        plot_combined=True,
        **kwargs_general_flux_map,
    )


def test_plot_flux_map_combined_models_list():

    fig = plot_flux_map(
        ds_all=ds_all_flux_with_sites_scaled,
        species=species,
        config_data=config_data,
        model_labels=model_labels,
        plot_combined=[True, True, False],
        **kwargs_general_flux_map,
    )


def test_plot_flux_map_multi_combined_models():

    fig = plot_flux_map(
        ds_all=ds_all_flux_with_sites_scaled,
        species=species,
        config_data=config_data,
        model_labels=model_labels,
        plot_combined=True,
        combined_models_dict={
            "All Mean": models,
            "Partial Mean": models[0:2],
        },
        **kwargs_general_flux_map,
    )


def test_plot_all_species_stacked_bar():
    """Stack ch4 and hfc134a (no color in the species palette) for the UK."""
    stacked_models = ["InTEM_NAME_EUROPE_EDGAR_old_format"]
    units = "Gg CO2-eq yr-1"
    stacked_start, stacked_end = "2022-01-01", "2024-01-01"

    ds_all_species = {}
    for stacked_species, stacked_period in [("ch4", "monthly"), ("hfc134a", "yearly")]:
        ds = read_model_output(
            data_dir,
            "flux",
            stacked_species,
            stacked_models,
            config_data,
            period=stacked_period,
        )
        ds_all_species[stacked_species] = slice_flux(
            ds,
            config_data,
            stacked_start,
            stacked_end,
            species=stacked_species,
            country_flux_units_print=units,
        )

    fig = plot_all_species_stacked_bar(
        ["ch4", "hfc134a"],
        ds_all_species,
        "UK",
        config_data=config_data,
        model_colors=set_model_colors(stacked_models),
        model_labels=set_model_labels(stacked_models, config_data, False),
        start_date=stacked_start,
        end_date=stacked_end,
        inventory_years=["2024"],
        inventory_filename="TEST_inventory",
        data_dir=data_dir,
    )
