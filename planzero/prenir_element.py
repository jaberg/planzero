import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dists
from numpyro.distributions import kl as kl_mod
from numpyro.distributions.truncated import LeftTruncatedDistribution

from .enums import GHG, PT, IPCC_Sector
from .nir2025 import (
    idx_of_ghg,
    idx_of_pt,
    idx_of_sector,
    idx_of_year,
    ktCO2e_dense_w_nan,
    near_zero_sector_ghgs,
)
from .regional_total_emissions_element import PseudoRegion
from .scenario_model import (
    AnnualKey,
    GeneralKey,
    ModelElement,
    Phase,
    VersionID,
    Workspace,
    define,
    varkey_property,
    years_key,
)
from .sector_total_emissions_element import PseudoSector
from .symmetric_blended_lognormal import (
    LeftTruncatedMixtureSameFamily,
    SymmetricBlendedLogNormal,
)


def abs_ktCO2e_weights(year:int) -> jnp.ndarray:
    # weights are abs( expected true value)
    # aka abs NIR2025 estimated national means
    abs_ktCO2e = np.zeros((len(IPCC_Sector), len(GHG), len(PT) - 1))
    arr_pt, arr_ca = ktCO2e_dense_w_nan()
    arr_idx_of_year = idx_of_year[year]
    abs_m_sgt = abs(arr_ca[:, :, arr_idx_of_year])
    abs_ktCO2e[:] = abs_m_sgt[:, :, None]

    abs_ktCO2e += np.where(np.isfinite(arr_pt[:, :, :, arr_idx_of_year]),
                           abs(arr_pt[:, :, :, arr_idx_of_year]),
                           0)

    # zero-out and ignore the tiny sector-gas combinations
    abs_ktCO2e[ abs_ktCO2e < 10 ] = 0
    return jnp.array(abs_ktCO2e / abs_ktCO2e.sum())


class SubtotalVarKey(GeneralKey, frozen=True):
    sector: IPCC_Sector | PseudoSector
    ghg: GHG|None
    region: PT | PseudoRegion
    nir_year: int
    months_ahead: int


class PreNIR_ModelElement(ModelElement):
    """
    Calculate a Pre-NIR-{year}-m{months_ahead} model metric. 
    """

    SubtotalVarKey = SubtotalVarKey

    nir_year:int # e.g. 2025
    months_ahead:int # e.g. 4
    nir_years_key:GeneralKey
    sector_ghg_nir_keys: dict[
            tuple[IPCC_Sector, GHG],
            dict[PT|PseudoRegion, GeneralKey]]
    sector_ghg_subtotal_keys: dict[
            IPCC_Sector,
            dict[GHG, GeneralKey|AnnualKey]]
    sector_region_ghg_subtotal_keys: dict[
            tuple[IPCC_Sector, PT],
            dict[GHG, GeneralKey|AnnualKey]]
    expect_all_sectors:bool

    def __init__(
            self,
            nir_year:int,
            months_ahead:int,
            nir_years_key:GeneralKey,
            sector_ghg_nir_keys: dict[
                tuple[IPCC_Sector, GHG],
                dict[PT|PseudoRegion, GeneralKey]],
            sector_ghg_subtotal_keys: dict[
                IPCC_Sector,
                dict[GHG, GeneralKey|AnnualKey]],
            sector_region_ghg_subtotal_keys: dict[
                tuple[IPCC_Sector, PT],
                dict[GHG, GeneralKey|AnnualKey]],
            expect_all_sectors:bool=True,
            ):
        super().__init__()
        self.nir_years_key = nir_years_key
        self.sector_ghg_nir_keys = sector_ghg_nir_keys
        self.sector_ghg_subtotal_keys = sector_ghg_subtotal_keys
        self.sector_region_ghg_subtotal_keys = sector_region_ghg_subtotal_keys
        self.expect_all_sectors = expect_all_sectors
        self.nir_year = nir_year
        self.months_ahead = months_ahead

    @staticmethod
    def element_identifier(nir_year, months_ahead) -> str:
        return f'PreNIR-{nir_year}-m{months_ahead}'

    @property
    def identifier(self) -> str:
        return self.element_identifier(self.nir_year, self.months_ahead)

    @property
    def version_id(self) -> VersionID:
        return (#1,
                #2, # truncation & mixture model handling
                3, # short-circuit skips missing data
                )

    @property
    def prediction_year(self) -> int:
        if self.nir_year == 2025 and self.months_ahead == 4:
            return 2022
        else:
            raise NotImplementedError(self.nir_year, self.months_ahead)

    def _subtotal_var_key(self, sector, ghg, region):
        return SubtotalVarKey(
                elem_id=self.identifier,
                name='subtotal',
                sector=sector,
                ghg=ghg,
                region=region,
                nir_year=self.nir_year,
                months_ahead=self.months_ahead)

    @varkey_property()
    def kl_keys(self) -> dict[
            tuple[IPCC_Sector,
                  GHG,
                  PT|PseudoRegion],
            SubtotalVarKey]:
        rval:dict[tuple[IPCC_Sector,
                        GHG,
                        PT|PseudoRegion],
                  SubtotalVarKey] = {}
        for sector in IPCC_Sector:
            for ghg in GHG:
                if (sector, ghg) in near_zero_sector_ghgs():
                    continue
                for pt in PT:
                    if pt == PT.XX:
                        continue
                    rval[sector, ghg, pt] = self._subtotal_var_key(sector, ghg, pt)
                rval[sector, ghg, PseudoRegion.NationalTotal] \
                        = self._subtotal_var_key(sector, ghg, PseudoRegion.NationalTotal)
        return rval

    @varkey_property()
    def prenir_score_key(self) -> SubtotalVarKey:
        return self._subtotal_var_key(
                PseudoSector.Total_with_LULUCF,
                ghg=None,
                region=PseudoRegion.NationalTotal)

    @define(prenir_score_key, prior_shape=[], posterior_only=True)
    @define(kl_keys, prior_shape=[], posterior_only=True)
    def model_element_postprocess(self, ws:Workspace):
        if ws.phase == Phase.Prior:
            # don't access the values to avoid sampling and slowing down MCMC
            pass
        elif ws.phase == Phase.Posterior:
            if self.nir_year == 2025 and self.months_ahead == 4:
                # hack - look up here which (sector, gas, region) to include
                # proper would be to do it in NIR2025_ModelElement
                arr_pt, _ = ktCO2e_dense_w_nan()
            else:
                raise NotImplementedError()
            prenir_score = jnp.zeros(())
            weights = abs_ktCO2e_weights(self.prediction_year)
            nir_years = ws.val.general[self.nir_years_key]
            for ii, nir_year in enumerate(list(nir_years)):
                if nir_year == self.prediction_year:
                    nir_idx_of_prediction_year = ii
                    break
            else:
                raise NotImplementedError(self.prediction_year, nir_years)

            for key in self.kl_keys.values():
                # short circuit if we have no NIR2025 data for this
                # (sector, ghg, region)
                # combination. The heuristically estimated distributions
                # are not good enough.
                if isinstance(key.region, PT):
                    region_idx = idx_of_pt[key.region]
                    sector_idx = idx_of_sector[key.sector]
                    ghg_idx = idx_of_ghg[key.ghg]
                    ktCO2e_2023 = arr_pt[sector_idx, ghg_idx, region_idx, -1]
                    if np.isnan(ktCO2e_2023):
                        ws.val.general[key] = jnp.zeros(())
                        continue

                assert isinstance(key.sector, IPCC_Sector)
                assert key.ghg is not None
                try:
                    nir_d = self.sector_ghg_nir_keys[key.sector, key.ghg]
                except KeyError:
                    if self.expect_all_sectors:
                        raise
                    else:
                        ws.val.general[key] = jnp.zeros(())
                        continue
                nir_dist_all_years_key = nir_d[key.region]
                nir_dist_all_years = ws.dist.general[nir_dist_all_years_key]
                # TODO: retrieve where the distributions are valid
                # see TODO nir2025_model.py:93
                if (isinstance(nir_dist_all_years, dists.ExpandedDistribution)
                    and isinstance(nir_dist_all_years.base_dist, SymmetricBlendedLogNormal)):
                    base_dist = nir_dist_all_years.base_dist
                    _, one = base_dist.shape()
                    assert one == 1, base_dist.shape()
                    # only integer getitem is implemented
                    nir_year_1 = base_dist[nir_idx_of_prediction_year]
                    nir_year = nir_year_1[0]
                else:
                    raise NotImplementedError(nir_dist_all_years)

                if isinstance(key.region, PT):
                    weight = .5 * weights[idx_of_sector[key.sector],
                                          idx_of_ghg[key.ghg],
                                          idx_of_pt[key.region]]
                    try:
                        pred_key = self.sector_region_ghg_subtotal_keys[key.sector, key.region][key.ghg]
                    except KeyError as err:
                        err.add_note(f'key={key}')
                        raise
                elif key.region in PseudoRegion:
                    assert key.region == PseudoRegion.NationalTotal
                    weight = 0.5 * weights[idx_of_sector[key.sector],
                                          idx_of_ghg[key.ghg],
                                          :].sum()
                    try:
                        pred_key = self.sector_ghg_subtotal_keys[key.sector][key.ghg]
                    except KeyError as err:
                        err.add_note(f'key={key}')
                        raise
                else:
                    raise NotImplementedError(key.region)

                if isinstance(pred_key, GeneralKey):
                    pred_dist = ws.dist.general[pred_key]
                elif isinstance(pred_key, AnnualKey):
                    pred_dist = ws.dist.annual[pred_key]
                else:
                    raise NotImplementedError(pred_key)
                helper_contrib = self._helper(ws, key, weight, nir_year, pred_dist)
                # there's nothing special about 1, but it is not expected that any model
                # is so bad that it's weighted KL is larger. Typically this is a
                # symptom of a modelling error.
                assert jnp.max(helper_contrib) <= 1, (
                    prenir_score, helper_contrib, key.sector, key.ghg, key.region)
                prenir_score += helper_contrib

            ws.val.general[self.prenir_score_key] = prenir_score
        else:
            raise NotImplementedError(ws.phase)

    def _helper(self, ws, key, weight, nir_year, pred_dist):
        model_years = ws.val.general[years_key]
        match_mask = model_years == self.prediction_year
        if jnp.any(match_mask):
            model_idx_of_prediction_year = jnp.argmax(match_mask)
        else:
            raise NotImplementedError(self.prediction_year)

        assert len(pred_dist._batch_shape) >= 2
        assert pred_dist._batch_shape[0] == ws.comp.model.n_posterior_years
        assert pred_dist._batch_shape[-1] == ws.n_mcmc

        # Exact SBLN-vs-distribution KL. Interpret the per-MCMC prediction
        # draws as n_mcmc equally-weighted mixture components with scalar
        # batch shape, matching the Normal-mixture PreNIR semantics.
        def _slice_param(x):
            if hasattr(x, 'ndim') and x.ndim > 0 and x.shape[0] == model_years.shape[0]:
                return x[model_idx_of_prediction_year]
            return x
        if isinstance(pred_dist, dists.Normal):
            base_year = jax.tree_util.tree_map(_slice_param, pred_dist)
            base_year._batch_shape = pred_dist.batch_shape[1:]

            mix_year = dists.MixtureSameFamily(
                    mixing_distribution=dists.Categorical(
                        probs=jnp.full(fill_value=1.0 / ws.n_mcmc,
                                       shape=(ws.n_mcmc,))),
                    component_distribution=base_year)
            pred_year = mix_year
        elif isinstance(pred_dist, LeftTruncatedDistribution):
            base_year = jax.tree_util.tree_map(_slice_param, pred_dist.base_dist)
            base_year._batch_shape = pred_dist.batch_shape[1:]

            mix_year = dists.MixtureSameFamily(
                    mixing_distribution=dists.Categorical(
                        probs=jnp.full(fill_value=1.0 / ws.n_mcmc,
                                       shape=(ws.n_mcmc,))),
                    component_distribution=base_year)

            # low's shape has been expanded to match pred_dist.shape by numpyro
            # but we're counting on it broadcasting on the first dimension (years)
            # and on the last dimension (mcmc samples)
            assert isinstance(pred_dist.low, (np.ndarray, jnp.ndarray)), pred_dist.low
            assert pred_dist.low.shape[0] == 1
            assert pred_dist.low.shape[-1] == 1
            pred_year = LeftTruncatedMixtureSameFamily(
                    base_dist=mix_year,
                    low=pred_dist.low[0, ..., 0])
        else:
            raise NotImplementedError(pred_dist)

        assert nir_year.shape() == ()
        assert pred_year.shape() == ()
        kl = kl_mod.kl_divergence(nir_year, pred_year)

        try:
            assert jnp.isfinite(kl), (key, pred_dist)
            assert kl.shape == ()
            assert weight.shape == ()
            assert float(kl) >= 0
            assert float(weight) >= 0
            ws.val.general[key] = kl
            return kl * weight
        except:
            breakpoint()
            raise
