from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import numpyro.distributions as dist
from jax.typing import ArrayLike
from numpyro.distributions import Distribution, constraints, kl
from numpyro.distributions.util import promote_shapes


class SymmetricBlendedLogNormal(Distribution):
    """A 3-element mixture model implementing a symmatric version of
    log-normal with a dead-zone around 0.
    """
    arg_constraints = {  # noqa: RUF012
        "mu": constraints.real,
        "scale_neg": constraints.positive,
        "scale_norm": constraints.positive,
        "scale_pos": constraints.positive,
        "transition_rate": constraints.positive,
        "norm_dominance": constraints.real,
        "deadzone": constraints.positive,
    }
    pytree_aux_fields = ("only_positive_support",)

    @property
    def support(self):
        if self.only_positive_support:
            return constraints.greater_than_eq(0.0)
        return constraints.real

    mu: jnp.ndarray
    scale_neg: jnp.ndarray
    scale_norm: jnp.ndarray
    scale_pos: jnp.ndarray
    transition_rate: jnp.ndarray
    norm_dominance: jnp.ndarray
    deadzone: jnp.ndarray
    only_positive_support: bool

    @classmethod
    def rolloff_relerr(cls, mu, rolloff, relerr, only_positive_support=False, **kwargs):
        """
        mu: the mean of the distribution it's "closeness" to 0 is measured relative to `rolloff`.
        rolloff: if small relative to abs(mu), the distribution is strongly one-sided. Considering mu as a parameter, it controls how sharply the distribution might change as mu approaches 0.
        relerr: if small relative to 1, the distribution is concentrated.
        """
        # relerr <= 0 will trigger constraints violation, catch earlier here
        # assert jnp.all(relerr > 0), relerr.min()

        # actually 0 maybe should work? not tested
        # assert jnp.all(rolloff > 0), rolloff.min()

        return cls(
            mu=mu,
            scale_neg=relerr / 3,
            scale_norm=rolloff * relerr / 3,
            scale_pos=relerr / 3,
            transition_rate=10.0 / rolloff,
            norm_dominance=10.0,
            deadzone=rolloff / 10,
            only_positive_support=only_positive_support,
            **kwargs)

    @property
    def rolloff(self):
        return self.deadzone * 10

    @property
    def relerr(self):
        return self.scale_neg * 3

    def __init__(self, mu=0, scale_neg=.1, scale_norm=1.0, scale_pos=.1,
                 transition_rate=1.0, norm_dominance=10.0, deadzone=1,
                 only_positive_support=False,
                 validate_args=None, dtype=jnp.float64):
        """mu is the mean of the distribution.

        When ``only_positive_support`` is True, the negative component has
        zero weight, the middle component is a ``TruncatedNormal`` with
        ``low=0``, and negative ``mu`` values are interpreted by magnitude on
        the positive side.
        In practice, it is not expected that mu will be negativewhen only_positive_support is True.
        In future, this combination may raise a NotImplementedError.
        """

        self.only_positive_support = bool(only_positive_support)

        # transition_rate dictates how sharply the mixture switches
        # norm_dominance dictates how wide the "normal" regime is around mu=0
        (self.mu, self.scale_neg, self.scale_norm, self.scale_pos,
         self.transition_rate, self.norm_dominance, self.deadzone) = \
            promote_shapes(
                jnp.array(mu, dtype=dtype),
                jnp.array(scale_neg, dtype=dtype),
                jnp.array(scale_norm, dtype=dtype),
                jnp.array(scale_pos, dtype=dtype),
                jnp.array(transition_rate, dtype=dtype),
                jnp.array(norm_dominance, dtype=dtype),
                jnp.array(deadzone, dtype=dtype))

        batch_shape = jnp.shape(self.mu)
        super().__init__(
            batch_shape=batch_shape,
            validate_args=validate_args)

    def __getitem__(self, item):
        # Select a single (or slice of) batch element. Parameters may have
        # shapes that are only broadcastable to ``batch_shape``, so broadcast
        # each one to the full batch shape before indexing.
        batch_shape = self.batch_shape
        kwargs = {}
        for name in self.arg_constraints:
            arr = getattr(self, name)
            broadcasted = jnp.broadcast_to(jnp.asarray(arr), batch_shape) \
                if batch_shape else jnp.asarray(arr)
            kwargs[name] = broadcasted[item]
        kwargs["only_positive_support"] = self.only_positive_support
        kwargs["validate_args"] = self._validate_args
        return type(self)(**kwargs)

    @property
    def mean(self) -> jnp.ndarray:
        """Analytic mixture mean, accounting for the lognormal components."""
        log_weights = self._get_log_weights()
        weights = jnp.exp(log_weights)  # batch_shape + (3,)

        log_loc = self._active_lognormal_mu()
        mean_neg = -jnp.exp(log_loc + 0.5 * self.scale_neg ** 2)
        if self.only_positive_support:
            mid = dist.TruncatedNormal(self.mu, self.scale_norm, low=0.0)
            mean_norm = mid.mean
            mean_neg = jnp.zeros_like(mean_norm)
        else:
            mean_norm = self.mu
        mean_pos = jnp.exp(log_loc + 0.5 * self.scale_pos ** 2)

        comp_means = jnp.stack([mean_neg, mean_norm, mean_pos], axis=-1)
        return jnp.sum(weights * comp_means, axis=-1)

    @property
    def variance(self) -> jnp.ndarray:
        # Analytic mixture variance of the three components. This mirrors the
        # moment calculation used by the mixture, including the log-normal
        # component moments (which depend on each component's own scale, not
        # only on the active-log-normal loc).
        log_weights = self._get_log_weights()
        weights = jnp.exp(log_weights)  # batch_shape + (3,)

        log_loc = self._active_lognormal_mu()

        # Negative log-normal component (negated).
        mean_neg = -jnp.exp(log_loc + 0.5 * self.scale_neg ** 2)
        var_neg = (jnp.exp(self.scale_neg ** 2) - 1.0) * jnp.exp(
            2.0 * log_loc + self.scale_neg ** 2)

        # Normal / truncated-normal component.
        if self.only_positive_support:
            mid = dist.TruncatedNormal(self.mu, self.scale_norm, low=0.0)
            mean_norm = mid.mean
            var_norm = mid.variance
            mean_neg = jnp.zeros_like(mean_norm)
            var_neg = jnp.zeros_like(var_norm)
        else:
            mean_norm = self.mu
            var_norm = self.scale_norm ** 2

        # Positive log-normal component.
        mean_pos = jnp.exp(log_loc + 0.5 * self.scale_pos ** 2)
        var_pos = (jnp.exp(self.scale_pos ** 2) - 1.0) * jnp.exp(
            2.0 * log_loc + self.scale_pos ** 2)

        comp_means = jnp.stack([mean_neg, mean_norm, mean_pos], axis=-1)
        comp_second_moments = jnp.stack(
            [var_neg + mean_neg ** 2,
             var_norm + mean_norm ** 2,
             var_pos + mean_pos ** 2],
            axis=-1)

        mix_mean = jnp.sum(weights * comp_means, axis=-1)
        mix_second = jnp.sum(weights * comp_second_moments, axis=-1)
        eps = 0 # 1e-20
        raw_rval = mix_second - mix_mean ** 2
        return jnp.where(raw_rval > eps, raw_rval, eps)

    def _get_log_weights(self):
        # Create logits that shift dominance based on the sign and magnitude of mu
        logit_neg = jnp.where(
            -self.mu > self.deadzone,
            (-self.mu - self.deadzone) * self.transition_rate,
            -jnp.inf)
        if self.only_positive_support:
            logit_neg = jnp.full_like(self.mu, -jnp.inf)
        logit_norm = self.norm_dominance * jnp.ones_like(self.mu)
        logit_pos = jnp.where(
            self.mu > self.deadzone,
            (self.mu - self.deadzone) * self.transition_rate,
            -jnp.inf)

        assert logit_neg.shape == logit_norm.shape == logit_pos.shape
        logits = jnp.stack([logit_neg, logit_norm, logit_pos], axis=-1)
        rval = jax.nn.log_softmax(logits, axis=-1)
        return rval

    def _active_lognormal_mu(self):
        """Return the mu corresponding to the negative or positive lognormal
        that would give it a mean of self.mu
        """
        # mean = exp(log(mu) + scale ** 2 / 2)
        # log_mean = log(mu) + scale ** 2 / 2
        # log_mean - scale ** 2 / 2 = log_mu
        # exp(log_mean - scale ** 2 / 2) = mu
        mean = self.mu
        if self.only_positive_support:
            scale = self.scale_pos
            mu = jnp.log(jnp.abs(mean) + 1e-6) - scale ** 2 / 2
            return mu
        scale = jnp.where(mean < 0, self.scale_neg, self.scale_pos)
        mu = jnp.log(jnp.abs(mean) + 1e-6) - scale ** 2 / 2
        return mu

    def sample(self, key:ArrayLike|None, sample_shape:tuple=()) -> jnp.ndarray:
        shape = tuple(sample_shape) + self.batch_shape
        if key is None:
            raise NotImplementedError()
        key_comp, key_neg, key_norm, key_pos = jrandom.split(key, 4)

        # 1. Sample which component is active based on weights
        log_weights = self._get_log_weights()
        try:
            comp = dist.Categorical(logits=log_weights, validate_args=False
                                    ).sample(key_comp, sample_shape)
        except ValueError as err:
            err.add_note(f"logits={log_weights}")
            err.add_note(f"max(logits)={log_weights.max()}")
            raise

        log_loc = self._active_lognormal_mu()

        # 3. Sample from all three distributions
        samp_neg = -dist.LogNormal(log_loc, self.scale_neg).sample(
            key_neg, sample_shape)
        if self.only_positive_support:
            samp_norm = dist.TruncatedNormal(
                    self.mu, self.scale_norm, low=0.0).sample(
                key_norm, sample_shape)
            samp_neg = jnp.zeros_like(samp_norm)
        else:
            samp_norm = dist.Normal(self.mu, self.scale_norm).sample(
                key_norm, sample_shape)
        samp_pos = dist.LogNormal(log_loc, self.scale_pos).sample(
            key_pos, sample_shape)

        # 4. Pick the correct sample based on the categorical draw
        # comp == 0 -> neg, comp == 1 -> norm, comp == 2 -> pos
        rval = jnp.where(comp == 0, samp_neg,
                 jnp.where(comp == 1, samp_norm, samp_pos))
        assert rval.shape == shape
        return rval

    def log_prob(self, value:ArrayLike, intermediates:list[Any]|None=None):
        if self._validate_args:
            self._validate_sample(value)
        if intermediates is not None:
            raise NotImplementedError(intermediates)

        log_weights = self._get_log_weights()
        log_loc = self._active_lognormal_mu()

        # --- SAFE EVALUATION TRICK ---
        # Provide strictly valid dummy values to the LogNormal log_prob to
        # prevent NaNs.  The jnp.where mask will discard the dummy evaluations
        # anyway.
        safe_val_for_neg = jnp.where(value < 0, -value, 1.0)
        safe_val_for_pos = jnp.where(value > 0, value, 1.0)

        # Component 0: Negative Log-Normal
        if self.only_positive_support:
            log_p_neg = jnp.full_like(jnp.asarray(value), -jnp.inf)
        else:
            log_p_neg = jnp.where(
                value < 0,
                dist.LogNormal(log_loc, self.scale_neg).log_prob(safe_val_for_neg),
                -jnp.inf
            )

        # Component 1: Normal / TruncatedNormal
        if self.only_positive_support:
            safe_val_for_norm = jnp.where(value >= 0, value, 0.0)
            log_p_norm = jnp.where(
                value >= 0,
                dist.TruncatedNormal(
                    self.mu, self.scale_norm, low=0.0).log_prob(safe_val_for_norm),
                -jnp.inf)
        else:
            log_p_norm = dist.Normal(self.mu, self.scale_norm).log_prob(value)

        # Component 2: Positive Log-Normal
        log_p_pos = jnp.where(
            value > 0,
            dist.LogNormal(log_loc, self.scale_pos).log_prob(safe_val_for_pos),
            -jnp.inf
        )

        # Combine using logsumexp:
        # log(w_neg*P_neg + w_norm*P_norm + w_pos*P_pos)
        components_log_prob = jnp.stack([
            log_weights[..., 0] + log_p_neg,
            log_weights[..., 1] + log_p_norm,
            log_weights[..., 2] + log_p_pos
        ], axis=-1)

        rval = jax.nn.logsumexp(components_log_prob, axis=-1)

        if isinstance(value, jnp.ndarray|np.ndarray):
            assert rval.shape == value.shape
        else:
            assert rval.shape == ()
        return rval


def _gauss_hermite(n_quad: int):
    """Return Gauss-Hermite nodes and weights scaled so that
    E[f] ~= sum_i weights_i * f(nodes_i) for a standard normal input f.

    hermgauss gives nodes for the weight exp(-t**2) (a N(0, 1/2) measure);
    scaling the nodes by sqrt(2) converts them to the N(0, 1) measure.
    """
    nodes, weights_unnorm = np.polynomial.hermite.hermgauss(n_quad)
    # hermgauss weights satisfy sum(weights) = sqrt(pi), so divide by sqrt(pi)
    # to turn the exponential-quadrature weights into expectation weights.
    return jnp.asarray(np.sqrt(2.0) * nodes), jnp.asarray(weights_unnorm) / jnp.sqrt(jnp.pi)


def _gauss_legendre_01(n_quad: int):
    """Return Gauss-Legendre nodes/weights mapped to [0, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    nodes_01 = 0.5 * (nodes + 1.0)
    weights_01 = 0.5 * weights
    return jnp.asarray(nodes_01), jnp.asarray(weights_01)


def _uniform_normal_mixture_log_prob(
        q_mu:jnp.ndarray, # (M,...)
        q_sigma:jnp.ndarray, # (M,...)
        x:jnp.ndarray, # (N,...)
        ) -> jnp.ndarray: # (N,...)
    """Log-density of an equally-weighted mixture of M normals,
    Q(x) = (1/M) * sum_m N(x | q_mu[m], q_sigma[m]).
    """
    (M, *_mushape) = q_mu.shape
    # Broadcast mixture components against x. q_mu/q_sigma are (M, *batchish).
    components = dist.Normal(q_mu[(slice(None),) + (None,) * (x.ndim)],
                             q_sigma[(slice(None),) + (None,) * (x.ndim)])
    log_q = jax.nn.logsumexp(components.log_prob(x[None, ...]), axis=0)
    rval = log_q - jnp.log(M)
    # When q params were broadcast-expanded to match p batch, collapse
    # singleton dims while preserving x.shape.
    while rval.ndim > x.ndim and rval.shape[0] == 1:
        rval = jnp.squeeze(rval, axis=0)
    while rval.ndim > x.ndim and rval.shape[-1] == 1:
        rval = jnp.squeeze(rval, axis=-1)
    assert rval.shape == x.shape
    return rval


def _q_log_prob(q_mu, q_sigma, q_dist, x):
    if q_dist is not None:
        return q_dist.log_prob(x)
    return _uniform_normal_mixture_log_prob(
            jnp.asarray(q_mu), jnp.asarray(q_sigma), x)


def _truncated_normal_cdf_transform_expectation(
        loc, scale, low, g, n_quad: int):
    """E[g(X)] for X ~ TruncatedNormal(loc, scale, low=low)."""
    nodes_01, weights_01 = _gauss_legendre_01(n_quad)
    base = dist.Normal(0.0, 1.0)
    alpha = (low - loc) / scale
    u0 = base.cdf(alpha)
    eps = jnp.asarray(1e-12, dtype=u0.dtype)
    u0 = jnp.clip(u0, 0.0, 1.0 - eps)
    z = 1.0 - u0
    u = u0 + z * nodes_01.reshape((n_quad,) + (1,) * len(jnp.shape(loc)))
    u = jnp.clip(u, eps, 1.0 - eps)
    x = loc + scale * jax.scipy.special.ndtri(u)
    weights = weights_01.reshape((n_quad,) + (1,) * len(jnp.shape(loc)))
    return jnp.sum(weights * g(x), axis=0)




def _uniform_normal_mixture_variance(q_mu, q_sigma):
    q_mu = jnp.asarray(q_mu)
    q_sigma = jnp.asarray(q_sigma)
    mix_mean = jnp.mean(q_mu, axis=0)
    mix_second = jnp.mean(q_sigma ** 2 + q_mu ** 2, axis=0)
    return mix_second - mix_mean ** 2


@jax.jit(static_argnames=['n_quad', 'clip'])
def kl_P_SBLN_Q_uniform_normal_mixture(
        p, # batch_shape
        q_mu, # (N,) + batch_shape
        q_sigma, # (N,) + batch_shape
        n_quad: int = 64,
        clip=True,
        q_dist=None,
        ) -> jnp.ndarray: # batch_shape

    p_shape = p.batch_shape
    v_nodes, v_weights = _gauss_hermite(n_quad)

    nodes = v_nodes.reshape((n_quad,) + (1,) * len(p_shape))
    weights_arr = v_weights.reshape((n_quad,) + (1,) * len(p_shape))

    # parameters of all three components
    # where Y corresponds to the [positive] log-domain
    # where X = exp(Y)
    y_mu = p._active_lognormal_mu()
    y_sigma_pos = p.scale_pos
    y_sigma_neg = p.scale_neg
    x_sigma = p.scale_norm

    # y_nodes: hermite points for positive mixture component
    # (note that the values of y_nodes may be negative numbers)
    y_nodes = nodes * y_sigma_pos + y_mu
    exp_y_nodes = jnp.exp(y_nodes)

    def _p_minus_q(x):
        # x has shape (n_quad,) + p.batch_shape. Q should be scalar-batch
        # (MixtureSameFamily) or have batch shape p.batch_shape. As a
        # compatibility path, if Q has an extra trailing batch axis of M
        # components, interpret it as a uniform mixture over that axis.
        p_log_prob = p.log_prob(x)
        if q_dist is not None:
            q_batch = q_dist.batch_shape
            x_for_q = x
            extra = len(q_batch) - len(p.batch_shape)
            if extra > 0 and q_batch[:len(p.batch_shape)] == p.batch_shape:
                # Append singleton axes for Q's trailing component dims.
                x_for_q = x.reshape(x.shape + (1,) * extra)
            q_log_prob = q_dist.log_prob(x_for_q)
        else:
            q_log_prob = _uniform_normal_mixture_log_prob(
                    jnp.asarray(q_mu), jnp.asarray(q_sigma), x)
        # Reduce any extra trailing component axes to a uniform mixture.
        while q_log_prob.ndim > p_log_prob.ndim:
            q_log_prob = jnp.moveaxis(q_log_prob, -1, 0)
            q_log_prob = jax.nn.logsumexp(q_log_prob, axis=0) - jnp.log(q_log_prob.shape[0])
        return p_log_prob - q_log_prob

    # Negative lognormal component. In only-positive-support mode this has
    # weight zero; still compute a safe finite integrand to avoid NaNs.
    neg_x = jnp.where(p.only_positive_support, exp_y_nodes, -exp_y_nodes)
    integrand_neg = _p_minus_q(neg_x)
    if p.only_positive_support:
        integrand_neg = jnp.zeros_like(integrand_neg)
    else:
        # If Q has no support on negative values, KL is +inf when the
        # negative component has positive weight.
        if q_dist is not None:
            q_neg = q_dist.log_prob(neg_x)
            try:
                neg_in_support = q_dist.support.check(neg_x)
            except Exception:
                neg_in_support = jnp.isfinite(q_neg)
        else:
            q_neg = _uniform_normal_mixture_log_prob(
                    jnp.asarray(q_mu), jnp.asarray(q_sigma), neg_x)
            neg_in_support = jnp.isfinite(q_neg)
        while q_neg.ndim > neg_x.ndim:
            q_neg = jnp.moveaxis(q_neg, -1, 0)
            q_neg = jax.nn.logsumexp(q_neg, axis=0) - jnp.log(q_neg.shape[0])
        while neg_in_support.ndim > neg_x.ndim:
            neg_in_support = jnp.any(neg_in_support, axis=0)
        neg_unsupported = jnp.any(~neg_in_support, axis=0)
        neg_has_mass = jnp.exp(p._get_log_weights())[..., 0] > 0
        neg_unsupported = jnp.broadcast_to(neg_unsupported, jnp.shape(neg_has_mass))
        mask = jnp.reshape((neg_has_mass & neg_unsupported), integrand_neg.shape[1:])
        integrand_neg = jnp.where(mask[None, ...], jnp.inf, integrand_neg)

    if p.only_positive_support:
        integrand_mid = _truncated_normal_cdf_transform_expectation(
                p.mu, x_sigma, jnp.asarray(0.0, dtype=x_sigma.dtype), _p_minus_q, n_quad)
    else:
        x_nodes = nodes * x_sigma + p.mu
        integrand_mid = (_p_minus_q(x_nodes) * weights_arr).sum(axis=0)

    integrand_pos = _p_minus_q(exp_y_nodes)

    # batch_shape + (3,)
    integrand = jnp.stack([
        (integrand_neg * weights_arr).sum(axis=0),
        integrand_mid,
        (integrand_pos * weights_arr).sum(axis=0),
        ], axis=-1)

    # batch_shape + (3,)
    mixture_weights = jnp.exp(p._get_log_weights())

    raw_kl = (integrand * mixture_weights).sum(axis=-1)
    if clip:
        return jnp.where(jnp.isinf(raw_kl), raw_kl, jnp.maximum(0, raw_kl))
    return raw_kl


def kl_divergence_uniform_normal_mixture_quad_p(
        p,
        q_mu,
        q_sigma,
        n_quad: int = 64,
        ) -> jnp.ndarray:
    # An alternate quadrature route that approximates the expectation over P
    # by a single moment-matched Gaussian with P's mixture mean and variance.
    # This is useful when the SBLN is the more concentrated distribution and
    # component-tailored nodes may not cover the relevant region well.
    if getattr(p, 'only_positive_support', False):
        raise NotImplementedError(
                'kl_divergence_uniform_normal_mixture_quad_p does not support '
                'only_positive_support=True')
    p_shape = p.batch_shape
    v_nodes, v_weights = _gauss_hermite(n_quad)
    # print(v_nodes)

    # Moment-match P.
    p_mean = p.mu
    p_std = jnp.sqrt(p.variance)
    assert p_mean.dtype == jnp.float64, p_mean.dtype
    assert p_std.dtype == jnp.float64
    assert q_mu.dtype == jnp.float64
    assert q_sigma.dtype == jnp.float64

    nodes = v_nodes.reshape((-1,) + (1,) * len(p_shape))
    weights_arr = v_weights.reshape((-1,) + (1,) * len(p_shape))
    x = p_mean + p_std * nodes

    # Re-weight the Gauss-Hermite nodes according to the ratio of the density
    # of P to the density of the Gaussian approximation used by the nodes.
    # Without this factor, the quadrature approximates an expectation under
    # the approximating Gaussian instead of under P.
    std_normal_log_prob = -0.5 * (nodes ** 2) - 0.5 * jnp.log(2.0 * jnp.pi)
    log_ratio = p.log_prob(x) - std_normal_log_prob
    importance_weights_unnorm = weights_arr * jnp.exp(log_ratio)
    importance_weights = importance_weights_unnorm / importance_weights_unnorm.sum()

    integrand = (
            p.log_prob(x)
            - _uniform_normal_mixture_log_prob(
                jnp.asarray(q_mu), jnp.asarray(q_sigma), x))
    raw_kl = (importance_weights * integrand).sum(axis=0)
    if raw_kl.shape == ():
        if raw_kl < -1e-6:
            print('x', x)
            print('p.log_prob(x)', p.log_prob(x))
            print('q.log_prob(x)', _uniform_normal_mixture_log_prob(
                jnp.asarray(q_mu), jnp.asarray(q_sigma), x))
            print('importance_weights', importance_weights)
            print('p log_weights', p._get_log_weights())

        if raw_kl < -1e-6:
            for ac in p.arg_constraints:
                print('p', ac, getattr(p, ac))
            print('p_mean', p_mean)
            print('p_std', p_std)
            print('q_mu', ", ".join(str(x) for x in list(q_mu[:20])))
            print('q_sigma', ", ".join(str(x) for x in list(q_sigma[:20])))
        assert float(raw_kl) > -1e-6

    rval = jnp.maximum(raw_kl, 0.0)
    assert rval.shape == p_shape
    return rval


@jax.jit(static_argnames=['n_quad'])
def kl_P_normal_Q_uniform_normal_mixture(p:dist.Normal,
                                         q_mu, q_sigma,
                                         n_quad: int = 64):
    # arrays of shape (n_quad,)
    v_nodes, v_weights = _gauss_hermite(n_quad)

    # arrays that will broadcast over batch_shape
    p_shape = p.batch_shape
    nodes = v_nodes.reshape((-1,) + (1,) * len(p_shape))
    weights = v_weights.reshape((-1,) + (1,) * len(p_shape))

    def f(x):
        return p.log_prob(x) - _uniform_normal_mixture_log_prob(q_mu, q_sigma, x)

    if p_shape == ():
        kl = (weights * f(p.mean + jnp.sqrt(p.variance) * nodes)).sum()
    else:
        raise NotImplementedError()
    return kl


def kl_divergence_uniform_normal_mixture(p, q_mu, q_sigma, n_quad: int = 64):
    assert q_sigma.shape == q_mu.shape
    # assert all(s > 0 for s in q_sigma), q_sigma  ## messes up jit

    q_shape = q_mu.shape
    p_shape = p.batch_shape
    try:
        assert len(q_shape) >= len(p_shape)
        if len(p_shape):
            qp_shape = q_shape[-len(p_shape):]

            assert len(qp_shape) == len(p_shape)
            for qpsi, psi in zip(qp_shape, p_shape):
                assert qpsi == psi or qpsi == 1
    except AssertionError as err:
        err.add_note('q_shape must explicitly include p_shape dims for broadcasting')
        err.add_note(f'p_shape={p_shape}')
        err.add_note(f'q_shape={q_shape}')
        raise

    if isinstance(p, SymmetricBlendedLogNormal):
        rval = kl_P_SBLN_Q_uniform_normal_mixture(
            p, q_mu, q_sigma, n_quad=n_quad)
    elif isinstance(p, dist.Normal):
        rval = kl_P_normal_Q_uniform_normal_mixture(
            p, q_mu, q_sigma, n_quad=n_quad)
    else:
        raise NotImplementedError(p)

    return rval


def _kl_sbln_to_distribution(p: SymmetricBlendedLogNormal, q: dist.Distribution,
                             n_quad: int = 32):
    # Q should have scalar/broadcastable batch shape; MixtureSameFamily is the
    # preferred representation for per-draw prediction mixtures.
    return kl_P_SBLN_Q_uniform_normal_mixture(
            p,
            q_mu=None,
            q_sigma=None,
            n_quad=n_quad,
            q_dist=q)


@kl.dispatch(dist.TransformedDistribution, dist.Normal)
def kl_divergence(p:dist.TransformedDistribution, q:dist.Normal) -> jnp.ndarray:
    if (len(p.transforms) == 1
        and isinstance(p.transforms[0], dist.transforms.AffineTransform)
        and p.transforms[0].loc == 0
        ):
        # p = base_dist * scale
        #
        # kl(p, q) = kl(base_dist * scale, q)
        # = kl(base_dist, q / scale)
        #
        # shift the normal parametrically
        scale = p.transforms[0].scale
        affine_q_loc = q.loc / scale
        affine_q_scale = q.scale / scale
        affine_q = dist.Normal(affine_q_loc, affine_q_scale)
        return kl.kl_divergence(p.base_dist, affine_q)
    else:
        raise NotImplementedError(p)


@kl.dispatch(SymmetricBlendedLogNormal, dist.Normal)
def kl_divergence(p:SymmetricBlendedLogNormal, q:dist.Normal) -> jnp.ndarray:  # noqa: F811
    n_quad = 32 # future env var?
    if q.batch_shape == ():
        n_missing_dims = 1 + len(p.batch_shape)
        rval = kl_divergence_uniform_normal_mixture(
                p,
                q_mu=jnp.array(q.loc)[(None,) * n_missing_dims],
                q_sigma=jnp.array(q.scale)[(None,) * n_missing_dims],
                n_quad=n_quad,
                )
        assert rval.shape == p.batch_shape
        return rval
    elif q.batch_shape == p.batch_shape:
        # TODO adapt kl_divergence_uniform_normal_mixture to work on broadcasted q_mu, q_sigma
        if isinstance(q.loc, (jnp.ndarray, int, float)):
            q_mu = jnp.zeros_like(p.mu) + q.loc
        else:
            raise NotImplementedError(q.loc)
        if isinstance(q.scale, (jnp.ndarray, int, float)):
            q_sigma = jnp.zeros_like(p.mu) + q.scale
        else:
            raise NotImplementedError(q.loc)
        rval = kl_divergence_uniform_normal_mixture(
                p,
                q_mu=q_mu[None, ...],
                q_sigma=q_sigma[None, ...],
                n_quad=n_quad,
                )
        assert rval.shape == p.batch_shape
        return rval
    else:
        raise NotImplementedError(q.batch_shape, p.batch_shape)


@kl.dispatch(SymmetricBlendedLogNormal, dist.Gamma)
def kl_divergence(p:SymmetricBlendedLogNormal, q:dist.Gamma) -> jnp.ndarray:  # noqa: F811
    return _kl_sbln_to_distribution(p, q)


@kl.dispatch(SymmetricBlendedLogNormal, dist.truncated.LeftTruncatedDistribution)
def kl_divergence(p:SymmetricBlendedLogNormal,
                  q:dist.truncated.LeftTruncatedDistribution) -> jnp.ndarray:  # noqa: F811
    return _kl_sbln_to_distribution(p, q)
