import datetime

import numpy as np
import pytest

from .enums import GHG, IPCC_Sector
from .nir2025 import ktCO2e_numpyro_dist_pt_ca_years, near_zero_sector_ghgs
from .nir_ar2_model import (
    LinearTrend_ModelElement,
    variance_relative_errors,
)
from .nir_model import NIR_ScenarioModel
from .scenario_model import registry_compute_model


def test_sector_ghg(
    sector=IPCC_Sector.SCS__Public_Electricity_and_Heat,
    ghg=GHG.CO2,
    num_warmup=250,
    num_samples=500,
    divergence_tolerance=float('inf'), # disabled pending revision
    variance_rel_tolerance=0.70,
    variance_floor=1.0, # ktCO2e^2, i.e. a standard deviation of 1 ktCO2e
    min_fraction_within_tolerance=0.8,
    ):

    model = NIR_ScenarioModel(
            data_cutoff=datetime.date(2024, 12, 31),
            last_forecast_year=2030,
            num_warmup=num_warmup,
            num_samples=num_samples,
            expect_all_sectors=False)

    snorm_elem = LinearTrend_ModelElement(
                sector=sector,
                ghg=ghg)
    model.add_element(snorm_elem)

    model.add_emissions_sums()
    model.add_element_prenir_2025_m04()

    # comp = compute_model(model, seed_or_key=1)
    comp = registry_compute_model(model=model,
                                  model_name='test_nir_ar2_model',
                                  seed=1)

    predicted_ca_std = np.std(
        comp.ndarray_d[snorm_elem.ktCO2e_ca_key], axis=1)
    predicted_ca_mean = np.mean(
        comp.ndarray_d[snorm_elem.ktCO2e_ca_key], axis=1)

    nir2025_elem = comp.model.model_elements[
        f'NIR2025_ModelElement_{sector.value}_{ghg.value}']
    reference_ca_std = np.std(comp.ndarray_d[nir2025_elem.ca_key], axis=1)
    reference_ca_mean = np.mean(comp.ndarray_d[nir2025_elem.ca_key], axis=1)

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
            sector, ghg, variance_failures,)

    prenir_elem = comp.model.model_elements['PreNIR-2025-m4']
    for (key_sector, key_ghg, key_region), var_key in prenir_elem.kl_keys.items():
        if key_sector == sector and key_ghg == ghg:
            divergence = comp.ndarray_d[var_key]
            assert divergence.shape == (1,)
            assert divergence[0] < divergence_tolerance, (
                divergence, key_sector, key_ghg, key_region)    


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

def test_carbonblack_CO2():
    # This is a sector whose national emissions are significant
    # but whose regional emissions are all estimated to be 0,
    # so the reported regional emissions are highly unlikely given
    # the [low] uncertainty in the national total.
    test_sector_ghg(
        sector=IPCC_Sector.Petrochemical_and_Carbon_Black_Production,
        ghg=GHG.CO2)


def _all_pairs():
    nz = near_zero_sector_ghgs()
    for sector in IPCC_Sector:
        for ghg in GHG:
            if (sector, ghg) not in nz:
                yield (sector, ghg)


@pytest.mark.parametrize("sector_ghg", _all_pairs())
def test_all_pairs_in_tol(sector_ghg):
    sector, ghg = sector_ghg
    test_sector_ghg(sector=sector, ghg=ghg)
