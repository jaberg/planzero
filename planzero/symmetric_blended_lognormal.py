from typing import Any, cast

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import numpyro.distributions as dist
from jax.typing import ArrayLike
from numpyro._typing import NumLike
from numpyro.distributions import Distribution, constraints, kl
from numpyro.distributions.constraints import Constraint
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
        """Analytic mixture mean, accounting for the lognormal components.

        When self.only_positive_support is False, this will be self.mu
        """
        if self.only_positive_support:
            log_weights = self._get_log_weights()
            weights = jnp.exp(log_weights)  # batch_shape + (3,)

            log_loc = self._active_lognormal_mu()
            mean_neg = -jnp.exp(log_loc + 0.5 * self.scale_neg ** 2)
            mid = dist.TruncatedNormal(self.mu, self.scale_norm, low=0.0)
            mean_norm = mid.mean
            mean_neg = jnp.zeros_like(mean_norm)
            mean_pos = jnp.exp(log_loc + 0.5 * self.scale_pos ** 2)

            comp_means = jnp.stack([mean_neg, mean_norm, mean_pos], axis=-1)
            return jnp.sum(weights * comp_means, axis=-1)
        else:
            return self.mu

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
            is_valid = self._validate_sample(value)
        else:
            is_valid = None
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
        if is_valid is None:
            return rval
        else:
            return jnp.where(is_valid, rval, -jnp.inf)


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
    u = u0 + z * nodes_01.reshape((n_quad,) + (1,) * len(jnp.shape(alpha)))
    u = jnp.clip(u, eps, 1.0 - eps)
    x = loc + scale * jax.scipy.special.ndtri(u)
    weights = weights_01.reshape((n_quad,) + (1,) * len(jnp.shape(alpha)))
    return jnp.sum(weights * g(x), axis=0)


@jax.jit(static_argnames=['n_quad'])
def _kl_sbln_to_distribution(p: SymmetricBlendedLogNormal,
                             q: dist.Distribution,
                             n_quad: int = 32) -> jnp.ndarray: # broadcast of p and q batch_shape
    v_nodes, v_weights = _gauss_hermite(n_quad)
    batch_shape = jax.lax.broadcast_shapes(p.batch_shape, q.batch_shape)
    print(batch_shape, p.batch_shape, q.batch_shape)
    nodes = v_nodes.reshape((n_quad,) + (1,) * len(batch_shape))
    weights_arr = v_weights.reshape((n_quad,) + (1,) * len(batch_shape))

    # parameters of all three components
    # where Y corresponds to the [positive] log-domain
    # where X = exp(Y)
    y_mu = p._active_lognormal_mu()
    y_sigma_pos = p.scale_pos

    # y_nodes: hermite points for positive mixture component
    # (note that the values of y_nodes may be negative numbers)
    y_nodes = nodes * y_sigma_pos + y_mu
    exp_y_nodes = jnp.exp(y_nodes)

    def _logp_minus_logq(x):
        assert q.support is not None, q
        p_log_prob = jnp.where(p.support(x),
                               p.log_prob(jnp.where(p.support(x), x, 0.5)),
                               -jnp.inf)
        q_log_prob = jnp.where(q.support(x),
                               q.log_prob(jnp.where(q.support(x), x, 0.5)),
                               -jnp.inf)
        return p_log_prob - q_log_prob

    if p.only_positive_support:
        integrand_mid = _truncated_normal_cdf_transform_expectation(
                p.mu, p.scale_norm,  #loc, scale
                low=jnp.full(fill_value=0.0, shape=batch_shape, dtype=p.scale_norm.dtype),
                g=_logp_minus_logq,
                n_quad=n_quad)
    else:
        integrand_mid = (_logp_minus_logq(nodes * p.scale_norm + p.mu) * weights_arr).sum(axis=0)

    # Negative lognormal component. In only-positive-support mode this has
    # weight zero; still compute a safe finite integrand to avoid NaNs.
    integrand_neg = jnp.where(p.only_positive_support,
                              jnp.zeros(()),
                              _logp_minus_logq(-exp_y_nodes))
    integrand_pos = _logp_minus_logq(exp_y_nodes)

    # batch_shape + (3,)
    integrand = jnp.stack([
        (integrand_neg * weights_arr).sum(axis=0),
        integrand_mid,
        (integrand_pos * weights_arr).sum(axis=0),
        ], axis=-1)

    # batch_shape + (3,)
    mixture_weights = jnp.exp(p._get_log_weights())

    raw_kl = (integrand * mixture_weights).sum(axis=-1)
    rval = jnp.maximum(0, raw_kl)
    assert rval.shape == batch_shape
    return rval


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
    return _kl_sbln_to_distribution(p, q)


@kl.dispatch(SymmetricBlendedLogNormal, dist.Gamma)
def kl_divergence(p:SymmetricBlendedLogNormal, q:dist.Gamma) -> jnp.ndarray:  # noqa: F811
    return _kl_sbln_to_distribution(p, q)


@kl.dispatch(SymmetricBlendedLogNormal, dist.truncated.LeftTruncatedDistribution)
def kl_divergence(p:SymmetricBlendedLogNormal,
                  q:dist.truncated.LeftTruncatedDistribution) -> jnp.ndarray:  # noqa: F811
    return _kl_sbln_to_distribution(p, q)


@kl.dispatch(SymmetricBlendedLogNormal, dist.MixtureSameFamily)
def kl_divergence(p:SymmetricBlendedLogNormal,
                  q:dist.MixtureSameFamily) -> jnp.ndarray:  # noqa: F811
    return _kl_sbln_to_distribution(p, q)


class LeftTruncatedMixtureSameFamily(Distribution):

    arg_constraints = {  # noqa: RUF012
        "low": constraints.real,
    }
    pytree_data_fields = ("base_dist", "low", "_support")

    def __init__(self, base_dist, low, validate_args=None):
        batch_shape = jax.lax.broadcast_shapes(base_dist.batch_shape, jnp.shape(low))
        self.base_dist = jax.tree.map(
            lambda p: promote_shapes(p, shape=batch_shape)[0], base_dist
        )
        print('__init__', batch_shape, self.base_dist.batch_shape, low)
        (self.low,) = promote_shapes(low, shape=batch_shape)
        self._support = constraints.greater_than_eq(cast(NumLike, low))
        super().__init__(batch_shape, validate_args=validate_args)

    @constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self) -> Constraint:
        return self._support

    def log_prob(self, value:ArrayLike, intermediates:list[Any]|None=None):
        assert isinstance(value, jnp.ndarray), value
        if isinstance(self.base_dist, dist.MixtureSameFamily):
            base_trunc = dist.LeftTruncatedDistribution(
                    base_dist=self.base_dist._component_distribution,
                    low=self.low)
            comp_logp = base_trunc.log_prob(value[..., None])
            mix_p = self.base_dist._mixing_distribution.probs
            assert isinstance(mix_p, jnp.ndarray)
            assert all(shape_ii == 1 for shape_ii in mix_p.shape[:-1])
            rval = jax.nn.logsumexp(jnp.log(mix_p) + comp_logp, axis=-1)
        else:
            raise NotImplementedError(self.base_dist)
        return rval


@kl.dispatch(SymmetricBlendedLogNormal, LeftTruncatedMixtureSameFamily)
def kl_divergence(p:SymmetricBlendedLogNormal,
                  q:LeftTruncatedMixtureSameFamily) -> jnp.ndarray:  # noqa: F811
    return _kl_sbln_to_distribution(p, q)
