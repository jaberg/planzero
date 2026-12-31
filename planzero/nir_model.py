import datetime

import jax.numpy as jnp
import numpy as np
from numpyro import distributions as dists

from .enums import GHG, PT, SPE, IPCC_Sector, LULUCF_Sectors
from .nir2025 import near_zero_sector_ghgs
from .prenir_element import PreNIR_ModelElement
from .regional_total_emissions_element import (
    PseudoRegion,
)
from .scenario_model import (
    AnnualKey,
    Computation,
    GeneralKey,
    ModelElement,
    Phase,
    ScenarioModel,
    VersionID,
    Workspace,
    access_annual,
    access_val,
    define_annual,
    varkey_property,
    years_key,
)
from .sector_total_emissions_element import (
    PseudoSector,
)


def _custom_sum(args_iter, assert_is_finite=True):
    args = list(args_iter)
    if len(args) == 0:
        raise NotImplementedError()
    elif len(args) == 1:
        rval = args[0]
    else:
        rval = sum(args)
    if assert_is_finite:
        assert jnp.all(jnp.isfinite(rval))
    return rval


class NIR_ModelElement(ModelElement):

    @property
    def provides_own_likelihood(self) -> bool:
        """True when the element supplies its own observation likelihood.

        Such elements must not also have a KL-based observation attached by
        ``Sector_GHG_Observation``, or the data would be counted twice.
        """
        return False

    @property
    def ktCO2e_emissions_ca(
            self,
            ) -> dict[tuple[IPCC_Sector, GHG], AnnualKey]:
        return {}

    @property
    def ktCO2e_emissions_ca_w_noise(
            self,
            ) -> dict[tuple[IPCC_Sector, GHG], AnnualKey]:
        """Optional override providing a noise-calibrated prediction for national
        emissions that has a higher variance than ktCO2e_emissions_ca in order
        to be a better visual match to NIR reported uncertainty. This property
        is used by PreNIR_ModelElement to calculate the KL divergence.

        It is defined only for national emissions in order to avoid issues with additivity
        when adding noise. That is, the ktCO2e_emissions_pt add up to the ktCO2e_emissions_ca,
        and this should be ktCO2e_emissions_ca + noise (subject to same truncation) and there
        is deliberately no ktCO2e_emissions_pt_w_noise so that there's no need to make the noise
        on such a term add up to something, such as e.g. the ktCO2e_emissions_ca_w_noise.
        """
        return self.ktCO2e_emissions_ca

    @property
    def ktCO2e_emissions_pt(
            self,
            ) -> dict[tuple[IPCC_Sector, GHG], dict[PT, AnnualKey]]:
        return {}

    @property
    def CAD_cashflow(
            self,
            ) -> dict[tuple[SPE, SPE, str], AnnualKey]:
        return {}


class Sector_GHG_Observation(ModelElement):
    """
    Predict emissions associated with a single (sector, ghg) pair
    by summing over emissions from provinces and territories """

    sector:IPCC_Sector
    ghg:GHG
    ktCO2e_pt_contributors:dict[PT, list[AnnualKey]]
    ktCO2e_ca_contributors:dict[str, list[AnnualKey]] # the str key here will just be "ca"
    _nir_ca_key:GeneralKey
    _nir_pt_keys:dict[PT, GeneralKey]
    fit_to_data:bool
    only_positive_support:bool

    def __init__(self,
                 sector:IPCC_Sector,
                 ghg:GHG,
                 nir_ca_key:GeneralKey,
                 nir_pt_keys:dict[PT, GeneralKey],
                 fit_to_data:bool=True,
                 only_positive_support:bool=False,
                 ):
        super().__init__()
        self.sector = sector
        self.ghg = ghg
        self.ktCO2e_pt_contributors = {pt: [] for pt in PT if pt != PT.XX}
        self.ktCO2e_ca_contributors = {'ca': [], 'ca_w_noise': []}
        self._nir_ca_key = nir_ca_key
        self._nir_pt_keys = nir_pt_keys
        self.fit_to_data = fit_to_data
        self.only_positive_support = only_positive_support

    @property
    def identifier(self) -> str:
        return f'Sector_GHG_Observation_{self.sector}_{self.ghg}'

    def add_contributor(self, pt_key_d:dict[PT, AnnualKey], ca_key:AnnualKey,
                        ca_w_noise_key:AnnualKey|None = None):
        for pt, key in pt_key_d.items():
            assert isinstance(key, AnnualKey)
            self.ktCO2e_pt_contributors[pt].append(key)
        self.ktCO2e_ca_contributors['ca'].append(ca_key)
        self.ktCO2e_ca_contributors['ca_w_noise'].append(ca_w_noise_key or ca_key)

    @varkey_property()
    def ktCO2e_ca(self) -> AnnualKey:
        return self.annual_key(f'ktCO2e_ca_{self.sector}_{self.ghg}_{self.fit_to_data}')

    @varkey_property()
    def ktCO2e_pt(self) -> dict[PT, AnnualKey]:
        return {pt: self.annual_key(f'ktCO2e_pt_{pt}_{self.sector}_{self.ghg}_{self.fit_to_data}')
                for pt in PT if pt != PT.XX}

    @varkey_property()
    def ktCO2e_ca_w_noise(self) -> AnnualKey:
        return self.annual_key(f'ktCO2e_ca_w_noise_{self.sector}_{self.ghg}_{self.fit_to_data}')


    @varkey_property()
    def nir_ca_key(self) -> GeneralKey:
        return self._nir_ca_key

    @varkey_property()
    def nir_pt_keys(self) -> dict[PT, GeneralKey]:
        return self._nir_pt_keys

    @property
    def version_id(self) -> VersionID:
        return (2, self.fit_to_data, self.only_positive_support)

    @varkey_property()
    def _contributors(self) -> dict[int, AnnualKey]:
        counter = 0
        rval = {}
        for keylist in self.ktCO2e_pt_contributors.values():
            for key in keylist:
                rval[counter] = key
                counter += 1
        for key in self.ktCO2e_ca_contributors['ca']:
            rval[counter] = key
            counter += 1
        return rval

    @property
    def _nir_years(self) -> int:
        return 2022 - 1990 + 1

    def _aggregate_contributors(self, keys:list[AnnualKey], ws:Workspace):
        if not keys:
            raise NotImplementedError()

        contrib_dists = []
        for key in keys:
            if key not in ws.dist.annual:
                raise NotImplementedError(key)
            contrib_dists.append(ws.dist.annual[key])

        if len(contrib_dists) == 1:
            # Preserve the exact contributor distribution (e.g. a
            # TruncatedNormal from LinearTrend_ModelElement) rather than
            # converting it to a moment-matched approximation.
            return contrib_dists[0]

        loc = jnp.zeros(())
        ssq = jnp.zeros(())
        for contrib_dist in contrib_dists:
            try:
                mean = contrib_dist.mean
                variance = contrib_dist.variance
            except Exception as err:
                raise NotImplementedError(contrib_dist) from err
            loc = loc + mean
            ssq = ssq + variance

        if self.only_positive_support:
            # TODO: when this starts actually happening, double-check it makes
            # sense in that context
            print('_aggregate_contributors approximating with Gamma distribution')
            mean_floor = jnp.asarray(1e-12, dtype=ssq.dtype)
            var_floor = jnp.asarray(1e-12, dtype=ssq.dtype)
            safe_mean = jnp.maximum(loc, mean_floor)
            safe_var = jnp.maximum(ssq, var_floor)
            return dists.Gamma(
                    concentration=safe_mean ** 2 / safe_var,
                    rate=safe_mean / safe_var)
        else:
            return dists.Normal(loc, jnp.sqrt(jnp.maximum(ssq, 0.0)))

    @access_val(nir_ca_key)
    @access_val(nir_pt_keys)
    @access_annual(_contributors, annual_shape=[])
    @define_annual(ktCO2e_ca, annual_shape=[])
    @define_annual(ktCO2e_pt, annual_shape=[])
    @define_annual(ktCO2e_ca_w_noise, annual_shape=[], posterior_only=True)
    def model_element_postprocess(self, ws:Workspace):

        # nir key
        n_nir_years = ws.dist.general[self.nir_ca_key].shape()[0]

        n_regions = 13
        obs_weight = jnp.ones((ws.n_years,) + ws.mcmc_broadcast_shape)
        for ii, (pt, keys) in enumerate(self.ktCO2e_pt_contributors.items()):

            if self.fit_to_data and ws.phase == Phase.Prior:
                ws.obs_weight.annual[self.ktCO2e_pt[pt]] = obs_weight
                assert ws.n_years >= n_nir_years, (ws.n_years, n_nir_years)
                if ws.n_years == n_nir_years:
                    ws.obs_dist.annual[self.ktCO2e_pt[pt]] = (
                            ws.dist.general[self.nir_pt_keys[pt]])
                else:
                    ws.obs_valid.annual[self.ktCO2e_pt[pt]] = (
                            jnp.array([True] * n_nir_years
                                      + [False] * (ws.n_years - n_nir_years)
                                      )[ws.mcmc_broadcast_index])
                    raise NotImplementedError('ws.obs_dist.annual[...] = ')

            ws.dist.annual[self.ktCO2e_pt[pt]] = self._aggregate_contributors(
                    keys, ws)

        if self.fit_to_data and ws.phase == Phase.Prior:
            ws.obs_weight.annual[self.ktCO2e_ca] = obs_weight * n_regions
            if ws.n_years == n_nir_years:
                ws.obs_dist.annual[self.ktCO2e_ca] = ws.dist.general[self.nir_ca_key]
            else:
                raise NotImplementedError()

        assert len(self.ktCO2e_ca_contributors) == 2 # ca, ca_w_noise
        ws.dist.annual[self.ktCO2e_ca] = self._aggregate_contributors(
                self.ktCO2e_ca_contributors['ca'], ws)

        if ws.phase == Phase.Posterior:
            ws.dist.annual[self.ktCO2e_ca_w_noise] = self._aggregate_contributors(
                    self.ktCO2e_ca_contributors['ca_w_noise'], ws)


class Sector_Sum_Over_GHG(ModelElement):
    """Compute a sum over the GHGs in a sector.
    This is used in reporting:
    * the regional totals support the panels on the top figure of the /model/foo/sector/bar page
    * the national total is used in the upper left of the top figure on /model/foo/sector/bar page
    * the national total is also used on the /model/foo page for this sector.
    """

    sector:IPCC_Sector
    use_distval_sum:bool
    ktCO2e_pt_contributors:dict[PT, list[AnnualKey]]
    ktCO2e_ca_contributors:dict[str, list[AnnualKey]]

    def __init__(self,
                 sector:IPCC_Sector,
                 use_dist_sum:bool=True):
        super().__init__()
        self.sector = sector
        self.use_dist_sum = use_dist_sum
        self.ktCO2e_pt_contributors = {pt: [] for pt in PT if pt != PT.XX}
        self.ktCO2e_ca_contributors = {'ca': []}

    @property
    def identifier(self) -> str:
        return f'Sector_Sum_Over_GHG_{self.sector}'

    @property
    def version_id(self) -> VersionID:
        return (1,)

    @varkey_property()
    def ktCO2e_ca(self) -> AnnualKey:
        return self.annual_key(f'ktCO2e_ca_{self.sector}_{self.use_dist_sum}')

    @varkey_property()
    def ktCO2e_pt(self) -> dict[PT, AnnualKey]:
        return {pt: self.annual_key(f'ktCO2e_{pt}_{self.sector}_{self.use_dist_sum}')
                for pt in PT if pt != PT.XX}

    def add_contributor(self, pt_key_d:dict[PT, AnnualKey], ca_key:AnnualKey):
        for pt, key in pt_key_d.items():
            self.ktCO2e_pt_contributors[pt].append(key)
        self.ktCO2e_ca_contributors['ca'].append(ca_key)

    @varkey_property()
    def _contributors(self) -> dict[int, AnnualKey]:
        counter = 0
        rval = {}
        for keylist in self.ktCO2e_pt_contributors.values():
            for key in keylist:
                rval[counter] = key
                counter += 1
        for key in self.ktCO2e_ca_contributors['ca']:
            rval[counter] = key
            counter += 1
        return rval

    @access_annual(_contributors, annual_shape=[])
    @define_annual(ktCO2e_ca, annual_shape=[], posterior_only=True)
    @define_annual(ktCO2e_pt, annual_shape=[], posterior_only=True)
    def model_element_postprocess(self, ws:Workspace):
        if ws.phase == Phase.Posterior:
            for ii, (pt, key) in enumerate(self.ktCO2e_pt.items()):
                for ikey in self.ktCO2e_pt_contributors[pt]:
                    bad = ~np.isfinite(np.asarray(ws.val.annual[ikey]))
                    if bad.any():
                        raise AssertionError(
                                f'non-finite contributor {ikey} for {pt} '
                                f'(sum key {key}): bad index {np.argwhere(bad)[:20].tolist()}, '
                                f'values {np.asarray(ws.val.annual[ikey])[bad][:10].tolist()}')
                ws.val.annual[key] = _custom_sum(
                        ws.val.annual[ikey] for ikey in self.ktCO2e_pt_contributors[pt])

            assert len(self.ktCO2e_ca_contributors) == 1
            ws.val.annual[self.ktCO2e_ca] = _custom_sum(
                    ws.val.annual[key] for key in self.ktCO2e_ca_contributors['ca'])


class Sum_Over_Sectors(ModelElement):
    """Compute a sum over the sectors of the NIR.
    This is used in reporting:
    * credible interval for 2050 emissions
    * probability of net-zero by 2050
    * top left corner of main model page figure (without LULUCF)
    * top left corner of main model page figure, lower panel (with LULUCF)
    """

    _sector_totals:dict[IPCC_Sector, AnnualKey]
    include_LULUCF:bool

    def __init__(self,
                 include_LULUCF:bool,
                 ):
        super().__init__()
        self._sector_totals = {}
        self.include_LULUCF = include_LULUCF

    @property
    def identifier(self) -> str:
        return f'Sum_Over_Sectors_{"w" if self.include_LULUCF else "wo"}_LULUCF'

    @property
    def version_id(self) -> VersionID:
        return (1,)

    def add_contributor(self, sector, key):
        assert sector not in self._sector_totals
        assert isinstance(sector, IPCC_Sector)
        if not self.include_LULUCF:
            assert sector not in LULUCF_Sectors
        self._sector_totals[sector] = key
    
    @varkey_property()
    def sector_totals(self) -> dict[IPCC_Sector, AnnualKey]:
        return self._sector_totals

    @varkey_property()
    def ktCO2e_ca(self) -> AnnualKey:
        return self.annual_key(f'ktCO2e_ca_{self.include_LULUCF}')

    @access_annual(sector_totals)
    @define_annual(ktCO2e_ca, annual_shape=[], posterior_only=True)
    def model_element_postprocess(self, ws:Workspace):
        if ws.phase == Phase.Posterior:
            totals = [ws.val.annual[key] for key in self.sector_totals.values()]
            if len(totals) == 0:
                # No contributing sectors, e.g. a LULUCF-only model when
                # excluding LULUCF: the total is zero.
                ws.val.annual[self.ktCO2e_ca] = jnp.zeros(
                        (ws.n_years,) + ws.mcmc_broadcast_shape)
            else:
                ws.val.annual[self.ktCO2e_ca] = _custom_sum(totals)


class SPE_Cashflow(ModelElement):
    """Tally up all of the annual transfers reported by NIR_ModelElement elements
    via element.CAD_cashflow() calls, which should be added to this
    element via add_flow().
    """

    _net_flow_keys:dict[tuple[SPE, SPE], AnnualKey]
    _flow_contributions:dict[tuple[SPE, SPE, str], AnnualKey]

    def __init__(self):
        super().__init__()
        self._net_annual_keys = {}
        self._net_flow_keys = {}
        self._flow_contributions = {}

    @property
    def version_id(self) -> VersionID:
        return (1,)

    def add_flow(self, key:AnnualKey, spe_src:SPE, spe_dst:SPE, reason:str):
        flowconkey = (spe_src, spe_dst, reason)
        assert flowconkey not in self._flow_contributions
        self._flow_contributions[flowconkey] = key

        flowkey = (spe_src, spe_dst)
        if flowkey not in self._net_flow_keys:
            self._net_flow_keys[flowkey] = self.annual_key(
                    f'net_flow_{spe_src.value}_to_{spe_dst.value}')

        for spe in (spe_src, spe_dst):
            if spe not in self._net_annual_keys:
                self._net_annual_keys[spe] = self.annual_key(f'net_{spe.value}')

    @varkey_property()
    def flow_contributions(self) -> dict[tuple[SPE, SPE, str], AnnualKey]:
        return self._flow_contributions

    @varkey_property()
    def net_flow_keys(self) -> dict[tuple[SPE, SPE], AnnualKey]:
        return self._net_flow_keys

    @varkey_property()
    def net_annual_keys(self) -> dict[SPE, AnnualKey]:
        return self._net_annual_keys

    @access_annual(flow_contributions)
    @define_annual(net_flow_keys, annual_shape=[], posterior_only=True)
    @define_annual(net_annual_keys, annual_shape=[], posterior_only=True)
    def model_element_postprocess(self, ws:Workspace):
        if ws.phase == Phase.Posterior:
            flow_summands:dict[tuple[SPE, SPE], list[jnp.ndarray]] = {}
            for (src, dst, _), key in self._flow_contributions.items():
                flow_summands.setdefault((src, dst), []).append(ws.val.annual[key])

            net_summands:dict[SPE, list[jnp.ndarray]] = {}
            for (src, dst), sum_args in flow_summands.items():
                net_flow = _custom_sum(sum_args)
                ws.val.annual[self.net_flow_keys[src, dst]] = net_flow
                net_summands.setdefault(src, []).append(-net_flow)
                net_summands.setdefault(dst, []).append(net_flow)

            for spe, net_args in net_summands.items():
                net = _custom_sum(net_args)
                ws.val.annual[self.net_annual_keys[spe]] = net


class NIR_ScenarioModel(ScenarioModel):

    expect_all_sectors:bool
    sum_over_sectors:dict[bool, Sum_Over_Sectors]
    sector_sum_over_ghg:dict[IPCC_Sector, Sector_Sum_Over_GHG]
    sector_ghg_observations:dict[tuple[IPCC_Sector, GHG], Sector_GHG_Observation]

    _spe_cashflow:SPE_Cashflow|None

    # only information available at or before this date
    # may be used as conditioning observations in Phase.Prior
    data_cutoff:datetime.date

    def __init__(self, *,
                 last_forecast_year:int,
                 data_cutoff:datetime.date=datetime.date(year=2025, month=12, day=31),
                 expect_all_sectors:bool=True,
                 **kwargs):
        if data_cutoff >= datetime.date(year=2025, month=12, day=31):
            last_observed_nir_year = 2023
        elif data_cutoff >= datetime.date(year=2024, month=12, day=31):
            last_observed_nir_year = 2022
        else:
            raise NotImplementedError(data_cutoff)

        super().__init__(
                first_year=1990,
                n_prior_years=last_observed_nir_year + 1 - 1990,
                n_posterior_years=last_forecast_year + 1 - 1990,
                **kwargs)
        self.data_cutoff = data_cutoff
        self.expect_all_sectors = expect_all_sectors
        self.sum_over_sectors = {}
        self.sector_sum_over_ghg = {}
        self.sector_ghg_observations = {}
        self._spe_cashflow = None

    def add_element(self, elem, *args, **kwargs):
        if isinstance(elem, SPE_Cashflow):
            assert self._spe_cashflow is None
            self._spe_cashflow = elem
        elif isinstance(elem, Sector_GHG_Observation):
            assert (elem.sector, elem.ghg) not in self.sector_ghg_observations
            self.sector_ghg_observations[elem.sector, elem.ghg] = elem
        elif isinstance(elem, Sector_Sum_Over_GHG):
            assert elem.sector not in self.sector_sum_over_ghg
            self.sector_sum_over_ghg[elem.sector] = elem
        elif isinstance(elem, Sum_Over_Sectors):
            assert elem.include_LULUCF not in self.sum_over_sectors
            self.sum_over_sectors[elem.include_LULUCF] = elem
        return super().add_element(elem, *args, **kwargs)

    def _latest_nir_model_element_before_cutoff(self, sector, ghg):
        assert isinstance(self.data_cutoff, datetime.date)
        if self.data_cutoff <= datetime.date(2024, 12, 31):
            from .nir2024_model import NIR2024_ModelElement
            nir_elem = NIR2024_ModelElement(
                    sector=sector,
                    ghg=ghg,
                    report_emissions=False)
        elif self.data_cutoff <= datetime.date(2025, 12, 31):
            from .nir2025_model import NIR2025_ModelElement
            nir_elem = NIR2025_ModelElement(
                    sector=sector,
                    ghg=ghg,
                    report_emissions=False)
        else:
            raise NotImplementedError()
        return nir_elem

    def _add_Sector_GHG_Observation(
            self,
            sector,
            ghg,
            mcmc_group,
            fit_to_data:bool,
            nir_elem,
            contributor_elem=None,
            ):
        from .nir2025 import emissions_can_be_negative
        from .nir_ar2_model import LinearTrend_ModelElement

        # A contributor that supplies its own likelihood (e.g. the Kalman
        # damped-trend model) must not also get the generic KL observation.
        effective_fit_to_data = (
                fit_to_data
                and not getattr(
                    contributor_elem, 'provides_own_likelihood', False))
        only_positive_support = (
                isinstance(contributor_elem, LinearTrend_ModelElement)
                and not emissions_can_be_negative(sector, ghg))
        sgo = Sector_GHG_Observation(
                sector=sector,
                ghg=ghg,
                nir_ca_key=nir_elem.ca_key,
                nir_pt_keys=nir_elem.pt_keys,
                fit_to_data=effective_fit_to_data,
                only_positive_support=only_positive_support,
                )
        self.add_element(sgo, mcmc_group=mcmc_group)
        self.mv.forgettable_dist_keys.update(
                sgo.ktCO2e_pt.values())
        self.mv.forgettable_dist_keys.add(
                sgo.ktCO2e_ca)
        return sgo

    @property
    def _iter_NIR_ModelElements_items(self):
        for elem_id, elem in self.model_elements.items():
            if isinstance(elem, NIR_ModelElement):
                yield elem_id, elem


    def add_emissions_sums(self, fit_to_data:bool=True):
        for include_LULUCF in [False, True]:
            self.add_element(
                    Sum_Over_Sectors(include_LULUCF=include_LULUCF),
                    mcmc_group=None)
        for elem_id, nme in list(self._iter_NIR_ModelElements_items):
            mcmc_group = self.mcmc_group_by_elemid[elem_id]
            for (sector, ghg), pt_key_d in nme.ktCO2e_emissions_pt.items():

                nir_elem = self._latest_nir_model_element_before_cutoff(sector, ghg)
                if nir_elem.identifier not in self.model_elements:
                    self.add_element(nir_elem, mcmc_group=mcmc_group)
                else:
                    nir_mcmc_group = self.mcmc_group_by_elemid[nir_elem.identifier]
                    if nir_mcmc_group != mcmc_group:
                        raise NotImplementedError(
                                elem_id,
                                mcmc_group,
                                nir_mcmc_group
                                )

                if (sector, ghg) not in self.sector_ghg_observations:
                    sgo = self._add_Sector_GHG_Observation(
                            sector, ghg, mcmc_group, fit_to_data,
                            nir_elem,
                            contributor_elem=nme)
                    if sector not in self.sector_sum_over_ghg:
                        ssog = Sector_Sum_Over_GHG(sector=sector)
                        self.add_element(ssog, mcmc_group=None)
                        self.sum_over_sectors[True].add_contributor(
                                sector=sector,
                                key=ssog.ktCO2e_ca)
                        if sector not in LULUCF_Sectors:
                            self.sum_over_sectors[False].add_contributor(
                                    sector=sector,
                                    key=ssog.ktCO2e_ca)
                    else:
                        ssog = self.sector_sum_over_ghg[sector]
                    ssog.add_contributor(sgo.ktCO2e_pt, sgo.ktCO2e_ca)
                else:
                    sgo = self.sector_ghg_observations[sector, ghg]

                sgo.add_contributor(
                        pt_key_d=pt_key_d,
                        ca_key=nme.ktCO2e_emissions_ca[sector, ghg],
                        ca_w_noise_key=nme.ktCO2e_emissions_ca_w_noise[sector, ghg])

            # end for (sector, ghg)
        # end for (elem_id, elem)

    # Compatibility wrappers for the sample-based APIs that used to live here.
    # New code should use SiteModelSummaryStats instead.

    def all_sector_echart_ktCO2e_sample(
            self,
            comp:Computation,
            ) -> dict[IPCC_Sector|PseudoSector, jnp.ndarray]:
        ktCO2e_sample = {}
        for sector in self.sector_sum_over_ghg:
            ktCO2e_sample[sector] = comp.ndarray_d[
                    self.sector_sum_over_ghg[sector].ktCO2e_ca]
        ktCO2e_sample[PseudoSector.Total_with_LULUCF] = comp.ndarray_d[
                self.sum_over_sectors[True].ktCO2e_ca]
        ktCO2e_sample[PseudoSector.Total_without_LULUCF] = comp.ndarray_d[
                self.sum_over_sectors[False].ktCO2e_ca]
        return ktCO2e_sample

    def per_sector_echart_ktCO2e_sample(
            self,
            comp:Computation,
            sector:IPCC_Sector,
            ghg:GHG|None
            ) -> dict[PT|PseudoRegion, jnp.ndarray]:

        ktCO2e_sample:dict[PT|PseudoRegion, jnp.ndarray] = {}
        regions = [pt for pt in PT if pt != PT.XX] + [PseudoRegion.NationalTotal]
        if ghg is None:
            for region in regions:
                if isinstance(region, PT):
                    ktCO2e_sample[region] = comp.ndarray_d[
                            self.sector_sum_over_ghg[sector].ktCO2e_pt[region]]
                else:
                    ktCO2e_sample[region] = comp.ndarray_d[
                            self.sector_sum_over_ghg[sector].ktCO2e_ca]
        else:
            for region in regions:
                if isinstance(region, PT):
                    ktCO2e_sample[region] = comp.ndarray_d[
                            self.sector_ghg_observations[sector, ghg].ktCO2e_pt[region]]
                else:
                    ktCO2e_sample[region] = comp.ndarray_d[
                            self.sector_ghg_observations[sector, ghg].ktCO2e_ca]
        return ktCO2e_sample

    def predicted_emissions_2050_MtCO2e_bounds_95(
            self,
            comp:Computation,
            ) -> tuple[float, float]:
        ktCO2e_sample = comp.ndarray_d[
                self.sum_over_sectors[False].ktCO2e_ca]
        model_years = np.asarray(comp.ndarray_d[years_key])
        match_mask = (model_years == 2050)
        if np.any(match_mask):
            model_idx_of_prediction_year = np.argmax(match_mask)
        else:
            raise NotImplementedError('no prediction for 2050')
        ktCO2e_2050 = ktCO2e_sample[model_idx_of_prediction_year]
        n_mcmc, = ktCO2e_2050.shape
        assert n_mcmc > 100
        unit_conversion = 1 / 1000 # ktCO2e -> MtCO2e
        lower, upper = np.quantile(ktCO2e_2050, [0.025, 0.975]) * unit_conversion
        return lower, upper

    # PRE-NIR

    def prenir_2025_m04_total_key(self) -> GeneralKey:
        return PreNIR_ModelElement.SubtotalVarKey(
                elem_id=PreNIR_ModelElement.element_identifier(2025, 4),
                name="subtotal",
                sector=PseudoSector.Total_with_LULUCF,
                ghg=None,
                region=PseudoRegion.NationalTotal,
                nir_year=2025,
                months_ahead=4)

    def prenir_2025_m04_sector_ghg_key(self, sector:IPCC_Sector, ghg:GHG) -> GeneralKey:
        return PreNIR_ModelElement.SubtotalVarKey(
                elem_id=PreNIR_ModelElement.element_identifier(2025, 4),
                name="subtotal",
                sector=sector,
                ghg=ghg,
                region=PseudoRegion.NationalTotal,
                nir_year=2025,
                months_ahead=4)

    def prediction_scores_prenir_2025_m04(self, comp:Computation):
        scores_ca = {}
        near_zero = near_zero_sector_ghgs()
        for sector in IPCC_Sector:
            scores_ca[sector] = {}
            for ghg in GHG:
                if (sector, ghg) not in near_zero:
                    sector_ghg_key = self.prenir_2025_m04_sector_ghg_key(sector, ghg)
                    sector_ghg_val = np.asarray(comp.ndarray_d[sector_ghg_key])
                    # remove the mcmc dim
                    assert sector_ghg_val.shape == (1,)
                    scores_ca[sector][ghg] = float(sector_ghg_val[0])
        total_key = self.prenir_2025_m04_total_key()
        total_val = comp.ndarray_d[total_key]
        assert total_val.shape == (1,)
        rval = {
                'weighted_divergence': float(total_val[0]),
                'scores_ca': scores_ca,
                }
        return rval

    # P-Emissions-Below-Thresh
    def p_net_zero_2050(self, comp:Computation) -> float:
        # TODO: assert years end at 2050
        idx_2050 = -1
        total_ems = comp.get_ndarray(
                self.sum_over_sectors[False].ktCO2e_ca,
                sample_if_necessary=True)
        rval = float(jnp.mean(total_ems[idx_2050] < 0))
        return rval

    def _sector_ghg_subtotals_w_noise_keys(self) -> dict[IPCC_Sector, dict[GHG, AnnualKey]]:
        rval = {sector: {} for sector in IPCC_Sector}
        for (sector, ghg), elem in self.sector_ghg_observations.items():
            rval[sector][ghg] = elem.ktCO2e_ca_w_noise
        return rval

    def add_element_prenir_2025_m04(self):
        from .nir2025_model import NIR2025_ModelElement
        nir_years_key = None
        sector_ghg_nir_keys = {}
        for (sector, ghg) in self.sector_ghg_observations:
            nir_elem = NIR2025_ModelElement(
                    sector=sector,
                    ghg=ghg,
                    report_emissions=False)
            nir_years_key = nir_elem.years_key
            self.add_element(nir_elem, mcmc_group=None)
            sector_ghg_nir_keys[sector, ghg] = nir_elem.ca_key

        assert nir_years_key is not None
        self.add_element(
                PreNIR_ModelElement(
                    nir_year=2025,
                    months_ahead=4,
                    nir_years_key=nir_years_key,
                    sector_ghg_nir_keys=sector_ghg_nir_keys,
                    sector_ghg_subtotal_keys=self._sector_ghg_subtotals_w_noise_keys(),
                    expect_all_sectors=self.expect_all_sectors),
                mcmc_group=None)


    def add_cost_sums(self):
        """Extend self.model_elements with summing model elements elements as required
        by NIR_ModelElement objects already in this model.

        * SPE_Cashflow_Sum_Over_Reasons for each necessary (SPE, SPE) pair
        * SPE_Net_Cashflow for each necessary SPE
        """
        spe_cashflow = SPE_Cashflow()
        assert self._spe_cashflow is None
        for elem_id, nme in list(self._iter_NIR_ModelElements_items):
            for (spe_src, spe_dst, reason), var_key in nme.CAD_cashflow.items():
                assert spe_src != spe_dst, (spe_src, spe_dst)
                spe_cashflow.add_flow(var_key, spe_src, spe_dst, reason)
        # all of the add_flows need to be called before add_element()
        # because, unlike accesses, declarations need to be all in place
        # once an element is added.
        self.add_element(spe_cashflow, mcmc_group=None)

    def all_SPE_echart_cost_sample(
            self,
            comp:Computation,
            ) -> dict[SPE, jnp.ndarray]:
        assert self._spe_cashflow is not None
        cost_sample:dict[SPE, jnp.ndarray] = {}
        for spe, net_key in self._spe_cashflow.net_annual_keys.items():
            cost_sample[spe] = comp.ndarray_d[net_key]
        return cost_sample
