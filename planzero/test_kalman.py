import math

import jax.numpy as jnp
import numpy as np

from .kalman import damped_trend_kalman


def test_kalman_loglik_matches_fixed_state_gaussian_observations():
    """With no process uncertainty the filter must reduce to simple Normals."""
    n_regions = 1
    n_draws = 1
    n_years = 2

    pt_var = jnp.array([0.3, 0.4]).reshape(n_years, n_regions, n_draws)
    ca_var = jnp.array([0.5, 0.6]).reshape(n_years, n_draws)
    pt_mean = jnp.array([0.1, -0.2]).reshape(n_years, n_regions, n_draws)
    ca_mean = jnp.array([1.3, 0.7]).reshape(n_years, n_draws)

    loglik, z_mean, z_var, _, loglik_by_year = damped_trend_kalman(
            phi=jnp.full((n_regions, n_draws), 0.5),
            sigma_g=jnp.zeros((n_regions, n_draws)),
            level_noise_coef=0.0,
            pt_loc=jnp.zeros((n_regions, n_draws)),
            pt_scale=jnp.ones((n_regions, n_draws)),
            target_pt_mean=pt_mean,
            target_pt_var=pt_var,
            target_ca_mean=ca_mean,
            target_ca_var=ca_var,
            x0_var_z=0.0,
            x0_var_g=0.0,
            )

    expected_by_year = []
    for ii in range(n_years):
        pt_sd2 = float(pt_var[ii, 0, 0])
        # The national observation is the sum of latent regional levels with
        # intercept sum(pt_loc) = 0.
        ca_sd2 = float(ca_var[ii, 0])
        pt_ll = -0.5 * (
                math.log(2 * math.pi * pt_sd2)
                + float(pt_mean[ii, 0, 0]) ** 2 / pt_sd2)
        ca_ll = -0.5 * (
                math.log(2 * math.pi * ca_sd2)
                + float(ca_mean[ii, 0]) ** 2 / ca_sd2)
        expected_by_year.append(pt_ll + ca_ll)

    np.testing.assert_allclose(
            loglik_by_year[0], expected_by_year, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(loglik[0], sum(expected_by_year),
                               rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(z_mean, 0.0, atol=1e-6)
    np.testing.assert_allclose(z_var, 0.0, atol=1e-6)


def test_level_noise_accumulates_without_observations():
    n_regions = 1
    n_draws = 1
    n_years = 3

    # With every observation masked and no growth, the level variance is the
    # running sum of the per-year innovations, which are proportional to the
    # target variance.
    target_pt_var = jnp.array([1.0, 2.0, 3.0]).reshape(n_years, n_regions, n_draws)
    _, z_mean, z_var, ca_var, _ = damped_trend_kalman(
            phi=jnp.zeros((n_regions, n_draws)),
            sigma_g=jnp.zeros((n_regions, n_draws)),
            level_noise_coef=1.0,
            pt_loc=jnp.zeros((n_regions, n_draws)),
            pt_scale=jnp.ones((n_regions, n_draws)),
            target_pt_mean=jnp.zeros((n_years, n_regions, n_draws)),
            target_pt_var=target_pt_var,
            target_ca_mean=jnp.zeros((n_years, n_draws)),
            target_ca_var=jnp.ones((n_years, n_draws)),
            x0_var_z=0.0,
            x0_var_g=0.0,
            pt_obs_mask=jnp.zeros((n_years, n_regions), dtype=bool),
            ca_obs_mask=jnp.zeros((n_years,), dtype=bool),
            )

    np.testing.assert_allclose(z_mean, 0.0, atol=1e-12)
    np.testing.assert_allclose(
            z_var[0, :, 0], [1.0, 3.0, 6.0], rtol=1e-9, atol=1e-9)
    # With one region and unit pt_scale, the national total is that region.
    np.testing.assert_allclose(
            ca_var[0], z_var[0, :, 0], rtol=1e-9, atol=1e-9)


def test_national_observation_updates_all_regions_jointly():
    n_regions = 2
    n_draws = 1

    # Make provincial observations effectively uninformative, leaving only the
    # national total.  Its innovation must update both regional states.
    _, z_mean, _, _, _ = damped_trend_kalman(
            phi=jnp.zeros((n_regions, n_draws)),
            sigma_g=jnp.zeros((n_regions, n_draws)),
            level_noise_coef=0.0,
            pt_loc=jnp.zeros((n_regions, n_draws)),
            pt_scale=jnp.ones((n_regions, n_draws)),
            target_pt_mean=jnp.zeros((1, n_regions, n_draws)),
            target_pt_var=jnp.full((1, n_regions, n_draws), 1e12),
            target_ca_mean=jnp.array([[3.0]]),
            target_ca_var=jnp.array([[0.1]]),
            x0_var_z=1.0,
            x0_var_g=0.0,
            )

    assert z_mean.shape == (n_draws, 1, n_regions)
    assert np.all(z_mean[0, 0] > 0.0)
    np.testing.assert_allclose(z_mean[0, 0, 0], z_mean[0, 0, 1],
                               rtol=1e-12, atol=1e-12)


def test_masked_provincial_observation_is_ignored():
    n_regions = 1
    n_draws = 1
    n_years = 2

    def run(pt_value, observed):
        return damped_trend_kalman(
                phi=jnp.zeros((n_regions, n_draws)),
                sigma_g=jnp.zeros((n_regions, n_draws)),
                level_noise_coef=0.0,
                pt_loc=jnp.zeros((n_regions, n_draws)),
                pt_scale=jnp.ones((n_regions, n_draws)),
                target_pt_mean=jnp.full(
                    (n_years, n_regions, n_draws), pt_value),
                target_pt_var=jnp.full(
                    (n_years, n_regions, n_draws), 0.1),
                # Zero matches the national intercept sum(pt_loc) = 0 so the
                # national observation is neutral in this test.
                target_ca_mean=jnp.zeros((n_years, n_draws)),
                target_ca_var=jnp.ones((n_years, n_draws)),
                x0_var_z=1.0,
                x0_var_g=0.0,
                pt_obs_mask=jnp.full((n_years, n_regions), observed),
                )

    ll_a, z_a, var_a, _, _ = run(100.0, observed=False)
    ll_b, z_b, var_b, _, _ = run(1e6, observed=False)

    # The masked rows must be completely absent from the likelihood and the
    # state update, no matter what placeholder value was used.
    np.testing.assert_allclose(z_a, z_b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(var_a, var_b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ll_a, ll_b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(z_a, 0.0, atol=1e-12)

    # The same value would move the state if it were treated as observed.
    _, z_observed, _, _, _ = run(100.0, observed=True)
    assert not np.allclose(z_a, z_observed)


def test_masked_national_observation_is_ignored():
    n_regions = 1
    n_draws = 1
    n_years = 2

    def run(ca_value, observed):
        return damped_trend_kalman(
                phi=jnp.zeros((n_regions, n_draws)),
                sigma_g=jnp.zeros((n_regions, n_draws)),
                level_noise_coef=0.0,
                pt_loc=jnp.zeros((n_regions, n_draws)),
                pt_scale=jnp.ones((n_regions, n_draws)),
                target_pt_mean=jnp.ones((n_years, n_regions, n_draws)),
                target_pt_var=jnp.full(
                    (n_years, n_regions, n_draws), 0.1),
                target_ca_mean=jnp.full((n_years, n_draws), ca_value),
                target_ca_var=jnp.full((n_years, n_draws), 0.5),
                x0_var_z=1.0,
                x0_var_g=0.0,
                ca_obs_mask=jnp.full((n_years,), observed),
                )

    ll_a, z_a, var_a, _, _ = run(0.0, observed=False)
    ll_b, z_b, var_b, _, _ = run(1e6, observed=False)

    np.testing.assert_allclose(z_a, z_b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(var_a, var_b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ll_a, ll_b, rtol=1e-12, atol=1e-12)

    _, z_observed, _, _, _ = run(0.0, observed=True)
    assert not np.allclose(z_a, z_observed)
