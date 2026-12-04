import datetime

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from .enums import GHG, PT, IPCC_Sector
from .kalman import damped_trend_kalman
from .nir2025 import (
    emissions_can_be_negative,
    idx_of_ghg,
    idx_of_sector,
    ktCO2e_dense_w_nan,
    ktCO2e_numpyro_dist_pt_ca_years,
    near_zero_sector_ghgs,
)
from .nir_model import (
    NIR_ModelElement,
    NIR_ScenarioModel,
)
from .scenario_model import (
    AnnualKey,
    GeneralKey,
    MCMC_Arguments,
    NUTS_Arguments,
    Phase,
    Workspace,
    access_annual,
    define,
    define_annual,
    varkey_property,
)
from .symmetric_blended_lognormal import SymmetricBlendedLogNormal

n_regions = 13


def _distribution_moments(distribution):
    """Return ``(mean, variance)`` for a distribution used as a target."""
    if isinstance(distribution, SymmetricBlendedLogNormal):
        return distribution.mean, distribution.variance
    if isinstance(distribution, dist.Normal):
        return distribution.loc, distribution.scale ** 2
    raise NotImplementedError(type(distribution))


class LinearTrend_ModelElement(NIR_ModelElement):
    sector: IPCC_Sector
    ghg: GHG
    _ktCO2e_ca_key: AnnualKey
    _ktCO2e_pt_keys: dict[PT, AnnualKey]

    sigma_g_coef = 0.01

    def __init__(self,
                 sector:IPCC_Sector,
                 ghg:GHG,
                 ):
        self.sector = sector
        self.ghg = ghg

        self._ktCO2e_ca_key = self.annual_key(
                f'ktCO2e_{self.sector.value}_{self.ghg.value}_ca')
        self._ktCO2e_pt_keys = {
                pt: self.annual_key(
                    f'ktCO2e_{self.sector.value}_{self.ghg.value}_{pt.value}')
                for pt in PT if pt != PT.XX}

    @classmethod
    def element_identifier(cls, sector, ghg):
        return f'LinearTrend_ModelElement_{sector.value}_{ghg.value}'

    @property
    def identifier(self):
        return self.element_identifier(self.sector, self.ghg)

    @property
    def version_id(self):
        # v4: nonnegative sector-gas emissions are reported as
        # TruncatedNormal(..., low=0) rather than Normal.
        # v5: raised empirical prior variance floor by several orders of magnitude
        return (5,
                self.sigma_g_coef,
                )

    @property
    def provides_own_likelihood(self) -> bool:
        return True

    @varkey_property()
    def cond_ca_key(self) -> GeneralKey:
        return self.general_key('cond_ca')

    @varkey_property()
    def cond_pt_keys(self) -> dict[PT, GeneralKey]:
        return {pt: self.general_key(f'cond_pt_{pt.value}')
                for pt in PT if pt != PT.XX}

    @varkey_property()
    def ktCO2e_ca_key(self) -> AnnualKey:
        return self._ktCO2e_ca_key

    @varkey_property()
    def ktCO2e_pt_keys(self) -> dict[PT, AnnualKey]:
        return self._ktCO2e_pt_keys

    def _empirical_prior_for_only_nationally_reported(self, ws):
        # This algorithm is used for sectors that are evidently not reported
        # provincially.
        # The provincial reports are all zero, no attempt to add up to
        # national total.
        _, arr_ca = ktCO2e_dense_w_nan()
        ca_totals = arr_ca[idx_of_sector[self.sector], idx_of_ghg[self.ghg]]

        ca_mean = np.mean(ca_totals)

        # without the floor (element 3)
        # there is a problem in the prior specification, which
        # allows strongly multimodal solution of a single random region
        # being solely reponsible for national total, and the rest confidently zero
        return (jnp.broadcast_to(ca_mean / 13, (13,) + ws.mcmc_broadcast_shape),
                jnp.broadcast_to(ca_mean * 2 / 13, (13,) + ws.mcmc_broadcast_shape),
                (jnp.array(ca_mean * 0.2)
                 if self.sector == IPCC_Sector.Nitric_Acid_Production
                 else jnp.array(ca_mean / 13))
                )

    def _default_empirical_prior(self, ws):
        # it's cheating to use data here, but
        # the scales are so wildly different it's hard to avoid
        # sharp curvatures without putting each PT on its own scale
        arr_pt, arr_ca = ktCO2e_dense_w_nan()

        # TODO: we don't even use emission_scale anymore
        debug = False

        if debug:
            print('arr_ca', arr_ca[idx_of_sector[self.sector],
                               idx_of_ghg[self.ghg],
                               ])

            from .nir2025 import (
                ktCO2e_numpyro_dist_pt_ca_years,
            )
            ca_dist, _ = ktCO2e_numpyro_dist_pt_ca_years(
                    self.sector, self.ghg,
                    year_0=ws.year_0,
                    n_years=34)
            print('mu', ca_dist.mu)

        pt_mean = np.nanmean(
                arr_pt[idx_of_sector[self.sector], idx_of_ghg[self.ghg]],
                dtype=np.float64,
                axis=1)
        pt_var = np.nanvar(
                arr_pt[idx_of_sector[self.sector], idx_of_ghg[self.ghg]],
                dtype=np.float64,
                axis=1)
        assert pt_var.shape == (n_regions,)
        relative_pt_mean = []
        relative_pt_scale = []
        assert isinstance(pt_var, np.ndarray)
        assert isinstance(pt_mean, np.ndarray)

        # don't normalize anything smaller than this
        min_scale_ktCO2e = 10

        for pt_var_ii, pt_mean_ii in zip(pt_var, pt_mean):
            if np.isfinite(pt_mean_ii):
                relative_pt_mean.append(pt_mean_ii)
                variance_baseline = (relative_pt_mean[-1] * .1) ** 2
            else:
                relative_pt_mean.append(10) # a small-ish amount?
                variance_baseline = (relative_pt_mean[-1] * .8) ** 2

            if np.isfinite(pt_var_ii):
                relative_pt_scale.append(
                        np.sqrt(min_scale_ktCO2e ** 2 + pt_var_ii + variance_baseline))
            else:
                relative_pt_scale.append(min_scale_ktCO2e ** 2 + variance_baseline)

        jnp_rel_pt_loc = jnp.array(relative_pt_mean, dtype=jnp.float64).reshape(
                (n_regions,) + ws.mcmc_broadcast_shape)
        jnp_rel_pt_scale = jnp.array(relative_pt_scale, dtype=jnp.float64).reshape(
                (n_regions,) + ws.mcmc_broadcast_shape)

        if debug:
            print('pt_var', pt_var)
            print('rel_loc', jnp_rel_pt_loc)
            print('rel_scale', jnp_rel_pt_scale)

        return jnp_rel_pt_loc, jnp_rel_pt_scale, 0

    def _empirical_prior(self, ws):
        if (self.sector in (
                IPCC_Sector.Ammonia_Production,
                IPCC_Sector.Nitric_Acid_Production,
                IPCC_Sector.Petrochemical_and_Carbon_Black_Production,
                )
            ):
            return self._empirical_prior_for_only_nationally_reported(ws)
        else:
            return self._default_empirical_prior(ws)

    def _target_moments(self, ws, masks):
        """Moment-match the reference distributions and align the data mask."""
        ca_dist = ws.dist.general[self.cond_ca_key]
        ca_mean, ca_var = _distribution_moments(ca_dist)

        pt_mean_d = []
        pt_var_d = []
        for pt in PT:
            if pt == PT.XX:
                continue
            pt_mean_ii, pt_var_ii = _distribution_moments(
                    ws.dist.general[self.cond_pt_keys[pt]])
            pt_mean_d.append(pt_mean_ii)
            pt_var_d.append(pt_var_ii)

        pt_mean = jnp.stack(pt_mean_d, axis=1)
        pt_var = jnp.stack(pt_var_d, axis=1)
        assert ca_mean.shape == (34,), ca_mean.shape
        assert ca_var.shape == (34,), ca_var.shape
        assert pt_mean.shape == (34, n_regions), pt_mean.shape
        assert pt_var.shape == (34, n_regions), pt_var.shape

        ca_observed = jnp.asarray(masks['ca'], dtype=bool)
        pt_observed = jnp.stack(
                [jnp.asarray(masks['pt'][pt], dtype=bool)
                 for pt in PT if pt != PT.XX],
                axis=1)
        assert ca_observed.shape == (34,), ca_observed.shape
        assert pt_observed.shape == (34, n_regions), pt_observed.shape

        # Posterior runs cover forecast years beyond the reference period.
        # Those years are not observed at all; the Kalman filter should simply
        # propagate the state through them.
        n_years = ws.n_years
        if n_years < ca_mean.shape[0]:
            ca_mean = ca_mean[:n_years]
            ca_var = ca_var[:n_years]
            pt_mean = pt_mean[:n_years]
            pt_var = pt_var[:n_years]
            ca_observed = ca_observed[:n_years]
            pt_observed = pt_observed[:n_years]
        elif n_years > ca_mean.shape[0]:
            extra_years = n_years - ca_mean.shape[0]
            ca_mean = jnp.concatenate([
                    ca_mean, jnp.zeros((extra_years,))])
            ca_var = jnp.concatenate([
                    ca_var, jnp.zeros((extra_years,))])
            pt_mean = jnp.concatenate([
                    pt_mean, jnp.zeros((extra_years, n_regions))])
            pt_var = jnp.concatenate([
                    pt_var, jnp.zeros((extra_years, n_regions))])
            ca_observed = jnp.concatenate([
                    ca_observed, jnp.zeros((extra_years,), dtype=bool)])
            pt_observed = jnp.concatenate([
                    pt_observed,
                    jnp.zeros((extra_years, n_regions), dtype=bool)])

        return (ca_mean, ca_var, pt_mean, pt_var,
                ca_observed, pt_observed)

    def _run_kalman(self, ws, masks):
        pt_loc, pt_scale, pt_floor = self._empirical_prior(ws)
        (ca_mean, ca_var, pt_mean, pt_var,
         ca_observed, pt_observed) = self._target_moments(ws, masks)
        n_target_years = 34

        if ws.phase == Phase.Prior:
            n_draws = 1
            add_draw = lambda arr: jnp.expand_dims(arr, axis=-1)
            phi_g = add_draw(ws.val.general['phi_g'])
            sigma_g = add_draw(ws.val.general['sigma_g'])
            sigma_proc = add_draw(ws.val.general['sigma_proc_init'])
            pt_loc = add_draw(pt_loc)
            pt_scale = add_draw(pt_scale)
            pt_floor = jnp.broadcast_to(
                    jnp.asarray(pt_floor), (n_regions, n_draws))
            ca_mean = add_draw(ca_mean)
            ca_var = add_draw(ca_var)
            pt_mean = jnp.expand_dims(pt_mean, axis=-1)
            pt_var = jnp.expand_dims(pt_var, axis=-1)
        else:
            n_draws = ws.n_mcmc
            phi_g = ws.val.general['phi_g']
            sigma_g = ws.val.general['sigma_g']
            sigma_proc = ws.val.general['sigma_proc_init']
            pt_loc = jnp.broadcast_to(pt_loc, (n_regions, n_draws))
            pt_scale = jnp.broadcast_to(pt_scale, (n_regions, n_draws))
            pt_floor = jnp.broadcast_to(
                    jnp.asarray(pt_floor), (n_regions, n_draws))
            ca_mean = jnp.broadcast_to(
                    ca_mean[:, None], (ws.n_years, n_draws))
            ca_var = jnp.broadcast_to(
                    ca_var[:, None], (ws.n_years, n_draws))
            pt_mean = jnp.broadcast_to(
                    pt_mean[:, :, None], (ws.n_years, n_regions, n_draws))
            pt_var = jnp.broadcast_to(
                    pt_var[:, :, None], (ws.n_years, n_regions, n_draws))

        assert phi_g.shape == (n_regions, n_draws), phi_g.shape
        assert sigma_g.shape == (n_regions, n_draws), sigma_g.shape
        assert sigma_proc.shape == (n_regions, n_draws), sigma_proc.shape
        assert ca_mean.shape == (ws.n_years, n_draws), ca_mean.shape
        assert pt_mean.shape == (ws.n_years, n_regions, n_draws), pt_mean.shape

        loglik, z_mean, z_var, loglik_by_year = damped_trend_kalman(
                phi=phi_g,
                sigma_g=sigma_g,
                sigma_proc=sigma_proc,
                pt_loc=pt_loc,
                pt_scale=pt_scale,
                pt_floor=pt_floor,
                target_pt_mean=pt_mean,
                target_pt_var=pt_var,
                target_ca_mean=ca_mean,
                target_ca_var=ca_var,
                ca_obs_weight=n_regions,
                pt_obs_mask=pt_observed,
                ca_obs_mask=ca_observed,
                )

        if ws.phase == Phase.Prior:
            # Only the 34 reference years carry information about parameters.
            observed_loglik = loglik_by_year[:, :n_target_years].sum(axis=1)
            numpyro.factor(
                    f'{self.identifier}_kalman_loglik',
                    observed_loglik[0])

        # `z_mean` and `z_var` are (draw, year, region); annual storage uses
        # year, region, draw.
        z_mean = jnp.moveaxis(z_mean, 0, -1)
        z_var = jnp.moveaxis(z_var, 0, -1)
        sigma_proc_by_year = jnp.broadcast_to(
                sigma_proc[None, :, :], z_var.shape)
        process_scale = jnp.sqrt(z_var + sigma_proc_by_year ** 2)

        if ws.phase == Phase.Prior:
            z_mean = z_mean[..., 0]
            process_scale = process_scale[..., 0]

        expected_shape = (
                (ws.n_years, n_regions)
                if ws.phase == Phase.Prior
                else (ws.n_years, n_regions, n_draws))
        assert z_mean.shape == expected_shape, z_mean.shape
        return z_mean, process_scale

    @define('phi_g_raw', prior_shape=[n_regions])
    @define('phi_g', prior_shape=[n_regions])
    @define('sigma_g_raw', prior_shape=[n_regions])
    @define('sigma_g', prior_shape=[n_regions])
    @define('sigma_proc_init_raw', prior_shape=[n_regions])
    @define('sigma_proc_init', prior_shape=[n_regions])
    @define(cond_ca_key, prior_shape=[34])
    @define(cond_pt_keys, prior_shape=[34])
    @define_annual('process_loc', annual_shape=[n_regions])
    @define_annual('process_scale', annual_shape=[n_regions])
    def model_element_prepare(self, ws:Workspace):
        # phi_g: damping the growth process
        ws.dist.general['phi_g_raw'] = dist.Kumaraswamy(1.25, 1.25).expand_by((n_regions,))
        ws.val.general['phi_g'] = ws.val.general['phi_g_raw'] * .1 + .9

        # how much innovation do we expect in growth from year to year?
        ws.dist.general['sigma_g_raw'] = dist.HalfNormal().expand_by((n_regions,))
        ws.val.general['sigma_g'] = ws.val.general['sigma_g_raw'] * self.sigma_g_coef

        ws.dist.general['sigma_proc_init_raw'] = dist.HalfNormal().expand_by((n_regions,))
        ws.val.general['sigma_proc_init'] = ws.val.general['sigma_proc_init_raw']

        target_masks = {}
        ca_dist, pt_dists_by_pt = ktCO2e_numpyro_dist_pt_ca_years(
                self.sector, self.ghg,
                year_0=ws.year_0,
                n_years=34,
                masks=target_masks)
        ws.dist.general[self.cond_ca_key] = ca_dist
        for pt, key in self.cond_pt_keys.items():
            ws.dist.general[key] = pt_dists_by_pt[pt]

        process_loc, process_scale = self._run_kalman(ws, target_masks)
        ws.val.annual['process_loc'] = process_loc
        ws.val.annual['process_scale'] = process_scale

    @access_annual('process_loc')
    @access_annual('process_scale')
    @define_annual(ktCO2e_ca_key, annual_shape=[])
    @define_annual(ktCO2e_pt_keys, annual_shape=[])
    def model_element_postprocess(self, ws:Workspace):
        assert n_regions == len(self.ktCO2e_pt_keys)

        pt_loc, pt_scale, pt_scale_floor = self._empirical_prior(ws)

        ktCO2e_mu = ws.val.annual['process_loc'] * pt_scale + pt_loc
        ktCO2e_sigma = ws.val.annual['process_scale'] * pt_scale + pt_scale_floor

        # axis=0 is years
        ktCO2e_sigma_ca = jnp.sqrt((ktCO2e_sigma ** 2).sum(axis=1))
        ktCO2e_mu_ca = ktCO2e_mu.sum(axis=1)

        if emissions_can_be_negative(self.sector, self.ghg):
            pt_dist_cls = dist.Normal
            ca_dist = dist.Normal(ktCO2e_mu_ca, ktCO2e_sigma_ca)
        else:
            pt_dist_cls = lambda loc, scale: dist.TruncatedNormal(
                    loc=loc, scale=scale, low=0.0)
            ca_dist = dist.TruncatedNormal(
                    loc=ktCO2e_mu_ca, scale=ktCO2e_sigma_ca, low=0.0)

        for ii, pt in enumerate(pt for pt in PT if pt != PT.XX):
            ws.dist.annual[self.ktCO2e_pt_keys[pt]] = pt_dist_cls(
                    ktCO2e_mu[:, ii],
                    ktCO2e_sigma[:, ii])

        ws.dist.annual[self.ktCO2e_ca_key] = ca_dist

    @property
    def ktCO2e_emissions_ca(
            self,
            ) -> dict[tuple[IPCC_Sector, GHG], AnnualKey]:
        rval = {}
        rval[self.sector, self.ghg] = self.ktCO2e_ca_key
        return rval

    @property
    def ktCO2e_emissions_pt(
            self,
            ) -> dict[tuple[IPCC_Sector, GHG], dict[PT, AnnualKey]]:
        rval = {}
        rval[self.sector, self.ghg] = self.ktCO2e_pt_keys
        return rval


class LinearTrend_ScenarioModel(NIR_ScenarioModel):

    special_handling = (
            ((IPCC_Sector.Aluminium_Production, GHG.SF6),),
            (),
            (),
            (),
            )

    def __init__(self,
                 data_cutoff:datetime.date,
                 last_forecast_year=2050,
                 sectors:type[IPCC_Sector]|list[IPCC_Sector]=IPCC_Sector,
                 ):
        """
        sectors: default to all sectors (site models require all sectors), but subsets can be used in testing
        """
        super().__init__(
                last_forecast_year=last_forecast_year,
                data_cutoff=data_cutoff,
                num_warmup=250,
                num_samples=500,
                expect_all_sectors=(sectors==IPCC_Sector),
                )

        # num samples can be larger if scenario_model/computation.py
        # can free some memory as it goes... as of writing, it does not.
        for sector in IPCC_Sector:
            for ghg in GHG:
                if (sector, ghg) not in near_zero_sector_ghgs():
                    if isinstance(sectors, list) and sector not in sectors:
                        pass
                    else:
                        mcmc_group = f'{sector.value}_{ghg.value}'
                        snorm_elem = LinearTrend_ModelElement(
                                    sector=sector,
                                    ghg=ghg)
                        self.add_element(snorm_elem, mcmc_group=mcmc_group)
                        self.mv.forgettable_dist_keys.update(
                                snorm_elem.ktCO2e_pt_keys.values())
                        self.mv.forgettable_dist_keys.add(
                                snorm_elem.ktCO2e_ca_key)

                        if (sector, ghg) in self.special_handling[0]:
                            self._MCMC_args_by_group[mcmc_group] = MCMC_Arguments(
                                    num_warmup=500,
                                    num_samples=self.MCMC_args.num_samples,
                                    NUTS_args=NUTS_Arguments())
                        elif (sector, ghg) in self.special_handling[1]:
                            self._MCMC_args_by_group[mcmc_group] = MCMC_Arguments(
                                    num_warmup=1000,
                                    num_samples=self.MCMC_args.num_samples,
                                    NUTS_args=NUTS_Arguments())
                        elif (sector, ghg) in self.special_handling[2]:
                            self._MCMC_args_by_group[mcmc_group] = MCMC_Arguments(
                                    num_warmup=500,
                                    num_samples=self.MCMC_args.num_samples,
                                    NUTS_args=NUTS_Arguments(target_accept_prob=.9))
                        elif (sector, ghg) in self.special_handling[3]:
                            self._MCMC_args_by_group[mcmc_group] = MCMC_Arguments(
                                    num_warmup=1000,
                                    num_samples=self.MCMC_args.num_samples,
                                    NUTS_args=NUTS_Arguments(target_accept_prob=.9))

        self.add_emissions_sums()
        self.add_element_prenir_2025_m04()
