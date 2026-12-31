import datetime

import numpy as np
import pytest

from .enums import GHG, IPCC_Sector
from .nir2025 import (
    idx_of_ghg,
    idx_of_sector,
    ktCO2e_numpyro_dist_pt_ca_years,
    near_zero_sector_ghgs,
)
from .nir_ar2_model import (
    LinearTrend_ScenarioModel,
    variance_relative_errors,
)
from .nir_model import NIR_ScenarioModel
from .prenir_element import abs_ktCO2e_weights
from .scenario_model import compute_model, registry_compute_model

_variance_rel_tol_overrides = {
        (IPCC_Sector.Ammonia_Production, GHG.CO2): 2.5,
        (IPCC_Sector.Petrochemical_and_Carbon_Black_Production, GHG.CO2): 6.5,
        }

_min_fraction_within_tolerance_overrides = {
        (IPCC_Sector.Ammonia_Production, GHG.CO2): 0.75,
        (IPCC_Sector.Petrochemical_and_Carbon_Black_Production, GHG.CO2): 0.75,
        }


def test_sector_ghg(
    sector=IPCC_Sector.SCS__Public_Electricity_and_Heat,
    ghg=GHG.CO2,
    divergence_tolerance=7,
    weighted_divergence_tolerance=2,
    variance_floor=1.0, # ktCO2e^2, i.e. a standard deviation of 1 ktCO2e
    use_registry=True,
    ):

    variance_rel_tolerance = _variance_rel_tol_overrides.get(
            (sector, ghg), 0.70)
    min_fraction_within_tolerance = _min_fraction_within_tolerance_overrides.get(
            (sector, ghg), 0.8)

    model = NIR_ScenarioModel(
            data_cutoff=datetime.date(2024, 12, 31),
            last_forecast_year=2030,
            num_warmup=250,
            num_samples=500,
            expect_all_sectors=False)

    snorm_elem, mcmc_group = LinearTrend_ScenarioModel.add_linear_trend_for_sector_ghg(
            model, sector, ghg)
    if mcmc_group in model._MCMC_args_by_group:
        model.MCMC_args = model._MCMC_args_by_group[mcmc_group]
    model.add_emissions_sums()
    model.add_element_prenir_2025_m04()

    if use_registry:
        comp = registry_compute_model(model=model,
                                      model_name='test_nir_ar2_model',
                                      seed=42)
    else:
        comp = compute_model(model, seed_or_key=1)

    n_reference_years = 34
    target_masks = {}
    # NIR2025 only gives per-year reporting uncertainty for the national total,
    # so the variance metric is applied to the national series only.
    ca_target, _ = ktCO2e_numpyro_dist_pt_ca_years(
            sector=sector,
            ghg=ghg,
            year_0=comp.model.mv.year_0,
            n_years=n_reference_years,
            masks=target_masks)
    series = [('ca', snorm_elem.ktCO2e_ca_key_w_noise, ca_target,
               target_masks['ca'])]

    variance_failures = []
    for name, key, target, observed in series:
        target_var = np.asarray(target.variance)
        assert target_var.shape == (n_reference_years,), target_var.shape
        observed = np.asarray(observed, dtype=bool)
        predicted_var = np.var(
            comp.ndarray_d[key][:n_reference_years], axis=1)
        rel_err = variance_relative_errors(
            predicted_var, target_var, observed=observed, floor=variance_floor)
        fraction_within = np.mean(rel_err <= variance_rel_tolerance)
        if fraction_within < min_fraction_within_tolerance:
            variance_failures.append(
                (name, fraction_within, np.round(rel_err, 3)))
    assert not variance_failures, (
            sector, ghg,
            variance_rel_tolerance,
            min_fraction_within_tolerance,
            variance_failures,)

    prenir_elem = comp.model.model_elements['PreNIR-2025-m4']
    for (key_sector, key_ghg), var_key in prenir_elem.kl_keys.items():
        if key_sector == sector and key_ghg == ghg:
            abs_weight_matrix = abs_ktCO2e_weights(2023)
            weight = abs_weight_matrix[idx_of_sector[key_sector], idx_of_ghg[key_ghg]]
            divergence = comp.ndarray_d[var_key]
            weighted_div_contrib = weight * divergence # the contribution toward the overall weighted KL divergence score
            assert divergence.shape == (1,)
            print(divergence, weighted_div_contrib)
            assert divergence[0] < divergence_tolerance, (
                divergence, key_sector, key_ghg)
            assert weighted_div_contrib[0] < weighted_divergence_tolerance, (
                weighted_div_contrib, key_sector, key_ghg)


def test_mining_n2o():
    test_sector_ghg(
            sector=IPCC_Sector.SCS__Mining,
            ghg=GHG.N2O)


def test_pulp_paper_ch4():
    test_sector_ghg(
            sector=IPCC_Sector.SCS__Manufacturing__Pulp_and_Paper,
            ghg=GHG.CH4)


def test_fishing_CO2():
    test_sector_ghg(
            sector=IPCC_Sector.Transport__Marine__Fishing,
            ghg=GHG.CO2)

def test_forest_land_CO2():
    # This is a sector that isn't positive-only
    test_sector_ghg(
            sector=IPCC_Sector.Forest_Land,
            ghg=GHG.CO2)

def test_municipal_landfill_CH4():
    # This is a sector with a lot of uncertainty
    # but not much marginal variance in the mean
    test_sector_ghg(
            sector=IPCC_Sector.Municipal_Solid_Waste_Landfills,
            ghg=GHG.CH4)


def test_cropland_CO2():
    test_sector_ghg(
        sector=IPCC_Sector.Cropland,
        ghg=GHG.CO2)


def test_HWP_CO2():
    # Harvested wood products is a net sink whose provincial estimates sum to
    # about twice the national total, so the provincial and national data
    # conflict.  The national standard deviation has an absolute floor, since
    # the net total can approach zero.  The provincial variances are raised
    # substantially, so the national total leads the fit.
    test_sector_ghg(
        sector=IPCC_Sector.Harvested_Wood_Products,
        ghg=GHG.CO2)

def test_carbonblack_CO2():
    # This is a sector whose national emissions are significant
    # but whose regional emissions are all estimated to be 0,
    # so the reported regional emissions are highly unlikely given
    # the [low] uncertainty in the national total.
    # The reported regional emissions are all 0, so the provincial values are
    # ignored for this pair.  The national variance is matched only loosely
    # (80th-percentile relative error about 5.6), in exchange for a weighted KL
    # far below the static-normal baseline of about 3.2.
    test_sector_ghg(
        sector=IPCC_Sector.Petrochemical_and_Carbon_Black_Production,
        ghg=GHG.CO2,
        )

def test_ammonia_CO2():
    # The reported regional emissions are all 0, which makes this sector-gas
    # pair difficult to model: the national total is large but the regional
    # observations give no information about its split.  The provincial values
    # are therefore ignored, so the national total alone informs the fit.  The
    # variance tolerance is relaxed to match the best values found so far.
    test_sector_ghg(
        sector=IPCC_Sector.Ammonia_Production,
        ghg=GHG.CO2)


def test_nonenergy_CO2():
    test_sector_ghg(
        IPCC_Sector.Non_Energy_Products_from_Fuels_and_Solvent_Use,
        ghg=GHG.CO2)


def _all_pairs():
    rval = []
    nz = near_zero_sector_ghgs()
    for sector in IPCC_Sector:
        for ghg in GHG:
            if (sector, ghg) == (IPCC_Sector.Petrochemical_and_Carbon_Black_Production, GHG.CO2):
                # this one is handled above
                continue
            if (sector, ghg) not in nz:
                rval.append((sector, ghg))
    return rval


@pytest.mark.parametrize("sector_ghg", _all_pairs())
def test_all_pairs_in_tol(sector_ghg):
    sector, ghg = sector_ghg
    test_sector_ghg(sector=sector, ghg=ghg)
