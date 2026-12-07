"""Small linear-Gaussian state-space helpers used by the damped-trend model.

The state convention used here is, for each region ``i``::

    x[2 * i]     = z_i   (latent emission level)
    x[2 * i + 1] = g_i   (damped latent growth)

so the joint state has dimension ``2 * n_regions``.  The national observation
is a noisy observation of the sum of the latent regional levels.  This module
deliberately avoids any dependence on the scenario-model machinery: it is a
pure JAX filter/smoother that can be called from a model element and
differentiated by HMC.
"""

import jax
import jax.numpy as jnp


def _filter_one(A, Q, H, c, y, R, x0, P0, obs_mask):
    """Filter and smooth one parameter draw.

    ``Q`` has shape ``(n_years, n_states, n_states)`` and is the process
    covariance added when predicting each year.  ``H`` and ``c`` have shapes
    ``(n_years, n_obs, n_states)`` and ``(n_years, n_obs)``, so the measurement
    map may differ by year.  ``y`` and ``R`` have shape
    ``(n_years, n_obs)``.  ``R`` is the diagonal measurement covariance, one
    variance per observation and year.  ``obs_mask`` has shape
    ``(n_years, n_obs)`` and is ``True`` where an observation was actually
    measured.  A ``False`` entry is skipped exactly as if that measurement did
    not exist: its row of ``H``, its intercept and its innovation are zeroed,
    and its measurement variance is replaced by a unit placeholder.  This
    leaves the log-determinant and the update of the remaining observations
    unchanged.
    """
    n_years = y.shape[0]
    n_states = A.shape[0]

    def step(carry, inputs):
        x, P, loglik = carry
        y_t, r_t, mask_t, Q_t, H_row, c_row = inputs

        x_pred = A @ x
        P_pred = A @ P @ A.T + Q_t

        H_t = jnp.where(mask_t[:, None], H_row, 0.0)
        c_t = jnp.where(mask_t, c_row, 0.0)
        y_t = jnp.where(mask_t, y_t, 0.0)
        R_t = jnp.where(mask_t, r_t, 1.0)

        S = H_t @ P_pred @ H_t.T + jnp.diag(R_t)
        innovation = y_t - H_t @ x_pred - c_t

        solved = jnp.linalg.solve(S, innovation)
        PHt = P_pred @ H_t.T

        x_next = x_pred + PHt @ solved
        P_next = P_pred - PHt @ jnp.linalg.solve(S, PHt.T)
        P_next = 0.5 * (P_next + P_next.T)

        sign, logdet = jnp.linalg.slogdet(S)
        del sign
        loglik_t = -0.5 * (
                jnp.sum(mask_t) * jnp.log(2.0 * jnp.pi)
                + logdet
                + innovation @ solved)

        return (x_next, P_next, loglik + loglik_t), (
                x_next, P_next, loglik_t)

    (_, _, loglik), (x_f, P_f, loglik_by_year) = jax.lax.scan(
            step, (x0, P0, jnp.array(0.0)), (y, R, obs_mask, Q, H, c))

    # Rauch-Tung-Striebel backward smoother.  The number of years is small
    # (34 in the NIR application), so an unrolled Python loop is fine and
    # keeps the expressions easy to read.
    x_s = [None] * n_years
    P_s = [None] * n_years
    x_s[-1] = x_f[-1]
    P_s[-1] = P_f[-1]

    for ii in range(n_years - 2, -1, -1):
        x_pred = A @ x_f[ii]
        P_pred = A @ P_f[ii] @ A.T + Q[ii + 1]
        # A small jitter keeps the gain well defined when a user supplies a
        # degenerate initial covariance and there is no process noise.
        P_pred = P_pred + jnp.eye(n_states) * 1e-12
        gain = P_f[ii] @ A.T @ jnp.linalg.inv(P_pred)
        x_s[ii] = x_f[ii] + gain @ (x_s[ii + 1] - x_pred)
        P_s[ii] = P_f[ii] + gain @ (P_s[ii + 1] - P_pred) @ gain.T
        P_s[ii] = 0.5 * (P_s[ii] + P_s[ii].T)

    return loglik, jnp.stack(x_s), jnp.stack(P_s), loglik_by_year


def damped_trend_kalman(
        phi,
        sigma_g,
        level_noise_coef,
        pt_loc,
        pt_scale,
        target_pt_mean,
        target_pt_var,
        target_ca_mean,
        target_ca_var,
        obs_var_scale=None,
        pt_floor=None,
        x0_var_z: float = 1.0,
        x0_var_g: float = 0.05 ** 2,
        pt_obs_mask=None,
        ca_obs_mask=None,
        ca_region_mask=None,
        ):
    """Run the joint damped-trend Kalman filter for a batch of parameter draws.

    Parameter arrays have shape ``(n_regions, n_draws)``, except
    ``level_noise_coef`` which is a scalar shared by all regions and draws.
    Target arrays have shape ``(n_years, n_regions, n_draws)`` for provinces
    and ``(n_years, n_draws)`` for the national total.  The return value is

    ``(loglik, z_mean, z_var, ca_var, loglik_by_year)`` with shapes
    ``(n_draws,)``, ``(n_draws, n_years, n_regions)``,
    ``(n_draws, n_years, n_regions)``, ``(n_draws, n_years)`` and
    ``(n_draws, n_years)``.  ``z_var`` is the marginal posterior variance of
    each latent level.  ``ca_var`` is the posterior variance of the national
    total, ``pt_scale`` weighted over the full regional covariance, in the
    same units as ``pt_scale``.

    The latent level of each region follows a random walk, driven by the
    growth state plus an innovation whose variance is
    ``level_noise_coef ** 2 * target_pt_var`` (in the latent units of
    ``pt_scale``).  The innovation therefore follows the target variance year
    by year.

    The national total is observed as the sum of the latent regional levels
    (with intercept ``sum(pt_loc)``).  ``obs_var_scale`` has shape
    ``(n_regions + 1,)`` and multiplies the target variance of each series,
    with the national series last.  It defaults to all ones.

    ``ca_region_mask`` has shape ``(n_years, n_regions)`` and is ``False``
    where a region is left out of the national observation in that year.  The
    region's latent level then does not contribute to the national total.

    ``pt_floor`` has shape ``(n_years, n_regions, n_draws)`` and adds a fixed
    extra variance ``pt_floor ** 2`` to each regional observation.  The
    national observation has no floor term.

    ``pt_obs_mask`` and ``ca_obs_mask`` have shapes ``(n_years, n_regions)``
    and ``(n_years,)`` and are ``True`` where the corresponding target is a
    real observation.  Missing entries are excluded from the likelihood and
    from the smoother update.  They are draw-independent and may be omitted,
    in which case all targets are treated as observed.
    """
    n_regions = phi.shape[0]
    n_draws = phi.shape[1]
    n_years = target_ca_mean.shape[0]
    n_states = 2 * n_regions
    n_obs = n_regions + 1

    if pt_obs_mask is None:
        pt_obs_mask = jnp.ones((n_years, n_regions), dtype=bool)
    else:
        pt_obs_mask = jnp.asarray(pt_obs_mask, dtype=bool)
        assert pt_obs_mask.shape == (n_years, n_regions), pt_obs_mask.shape
    if ca_obs_mask is None:
        ca_obs_mask = jnp.ones((n_years,), dtype=bool)
    else:
        ca_obs_mask = jnp.asarray(ca_obs_mask, dtype=bool)
        assert ca_obs_mask.shape == (n_years,), ca_obs_mask.shape
    if ca_region_mask is None:
        ca_region_mask = jnp.ones((n_years, n_regions), dtype=bool)
    else:
        ca_region_mask = jnp.asarray(ca_region_mask, dtype=bool)
        assert ca_region_mask.shape == (n_years, n_regions), ca_region_mask.shape
    ca_region_weight = ca_region_mask.astype(jnp.float64)
    obs_mask = jnp.concatenate(
            [pt_obs_mask, ca_obs_mask[:, None]], axis=1)

    if obs_var_scale is None:
        obs_var_scale = jnp.ones((n_obs,))
    else:
        obs_var_scale = jnp.asarray(obs_var_scale, dtype=jnp.float64)
        assert obs_var_scale.shape == (n_obs,), obs_var_scale.shape
    if pt_floor is None:
        pt_floor = jnp.zeros((n_years, n_regions, n_draws))
    else:
        pt_floor = jnp.broadcast_to(
                jnp.asarray(pt_floor, dtype=jnp.float64),
                (n_years, n_regions, n_draws))

    z_idx = jnp.arange(0, n_states, 2)
    g_idx = z_idx + 1

    def one_draw(
            phi_i,
            sigma_g_i,
            pt_loc_i,
            pt_scale_i,
            pt_floor_i,
            pt_mean_i,
            pt_var_i,
            ca_mean_i,
            ca_var_i,
            ):
        A = jnp.zeros((n_states, n_states))
        H = jnp.zeros((n_years, n_obs, n_states))
        c = jnp.zeros((n_years, n_obs))

        for ii in range(n_regions):
            z_ii = 2 * ii
            g_ii = 2 * ii + 1
            A = A.at[z_ii, z_ii].set(1.0)
            A = A.at[z_ii, g_ii].set(1.0)
            A = A.at[g_ii, g_ii].set(phi_i[ii])
            H = H.at[:, ii, z_ii].set(pt_scale_i[ii])
            H = H.at[:, n_regions, z_ii].set(
                    pt_scale_i[ii] * ca_region_weight[:, ii])
            c = c.at[:, ii].set(pt_loc_i[ii])
        c = c.at[:, n_regions].set(
                (ca_region_weight * pt_loc_i[None, :]).sum(axis=1))

        level_var = (level_noise_coef ** 2) * pt_var_i / pt_scale_i[None, :] ** 2
        Q_diag = jnp.zeros((n_years, n_states))
        Q_diag = Q_diag.at[:, z_idx].set(level_var)
        Q_diag = Q_diag.at[:, g_idx].set(sigma_g_i ** 2)
        Q = jax.vmap(jnp.diag)(Q_diag)

        x0 = jnp.zeros((n_states,))
        P0 = jnp.zeros((n_states, n_states))
        for ii in range(n_regions):
            P0 = P0.at[2 * ii, 2 * ii].set(x0_var_z)
            P0 = P0.at[2 * ii + 1, 2 * ii + 1].set(x0_var_g)

        floor_var_i = pt_floor_i ** 2
        obs_var = jnp.concatenate([
                pt_var_i * obs_var_scale[None, :n_regions] + floor_var_i,
                (ca_var_i * obs_var_scale[n_regions])[:, None],
                ], axis=1)
        obs_val = jnp.concatenate([
                pt_mean_i,
                ca_mean_i[:, None],
                ], axis=1)

        loglik, x_s, cov_s, loglik_by_year = _filter_one(
                A=A,
                Q=Q,
                H=H,
                c=c,
                y=obs_val,
                R=obs_var,
                x0=x0,
                P0=P0,
                obs_mask=obs_mask,
                )

        z_mean = x_s[:, z_idx]
        z_cov = cov_s[:, z_idx[:, None], z_idx[None, :]]
        z_var = jnp.diagonal(z_cov, axis1=1, axis2=2)
        ca_var = jnp.einsum('r,trs,s->t', pt_scale_i, z_cov, pt_scale_i)
        return loglik, z_mean, z_var, ca_var, loglik_by_year

    loglik, z_mean, z_var, ca_var, loglik_by_year = jax.vmap(one_draw)(
            phi.T,
            sigma_g.T,
            pt_loc.T,
            pt_scale.T,
            jnp.moveaxis(pt_floor, -1, 0),
            jnp.moveaxis(target_pt_mean, -1, 0),
            jnp.moveaxis(target_pt_var, -1, 0),
            jnp.moveaxis(target_ca_mean, -1, 0),
            jnp.moveaxis(target_ca_var, -1, 0),
            )
    assert z_mean.shape == (n_draws, n_years, n_regions), z_mean.shape
    assert z_var.shape == (n_draws, n_years, n_regions), z_var.shape
    assert ca_var.shape == (n_draws, n_years), ca_var.shape
    assert loglik.shape == (n_draws,), loglik.shape
    assert loglik_by_year.shape == (n_draws, n_years), loglik_by_year.shape
    return loglik, z_mean, z_var, ca_var, loglik_by_year
