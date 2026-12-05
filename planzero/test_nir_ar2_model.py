import datetime

import numpy as np

from .enums import GHG, IPCC_Sector
from .nir_ar2_model import (
    LinearTrend_ModelElement,
)
from .nir_model import NIR_ScenarioModel
from .scenario_model import compute_model


def test_sector_ghg(
    sector=IPCC_Sector.SCS__Public_Electricity_and_Heat,
    ghg=GHG.CO2,
    num_warmup=250,
    num_samples=500,
    divergence_tolerance=1.0, # I'm not sure what this should be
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

    comp = compute_model(model, seed_or_key=1)

    predicted_ca_std = np.std(
        comp.ndarray_d[snorm_elem.ktCO2e_ca_key], axis=1)
    predicted_ca_mean = np.mean(
        comp.ndarray_d[snorm_elem.ktCO2e_ca_key], axis=1)

    nir2025_elem = comp.model.model_elements[
        f'NIR2025_ModelElement_{sector.value}_{ghg.value}']
    reference_ca_std = np.std(comp.ndarray_d[nir2025_elem.ca_key], axis=1)
    reference_ca_mean = np.std(comp.ndarray_d[nir2025_elem.ca_key], axis=1)

    # TODO: some atol rtol type assertion that means and stds are
    #       close enough, often enough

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
