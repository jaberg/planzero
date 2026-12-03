import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpyro.distributions as dist
from numpyro.distributions import kl as kl_mod

from .symmetric_blended_lognormal import (
    LeftTruncatedMixtureSameFamily,
    SymmetricBlendedLogNormal,
    _kl_sbln_to_distribution,
)


def test_gh_invalid():
    sbln = SymmetricBlendedLogNormal.rolloff_relerr(
            mu=1000,
            rolloff=100,
            relerr=.1)
    print(sbln._get_log_weights())
    comp = sbln.sample(jrandom.key(12345), sample_shape=())
    print(comp)
    # This is failing on GH but working on my computer.
    # Looking at source online, suggests that it should be failing
    # because "real" constraint on Categorical forbids -inf.
    # I am trying again with validate_args=False on the Categorical
    # on line 110.


def test_kl_zero_for_perfect_normal_fit():
    # With mu=0 and a large deadzone, P reduces to N(0, 1.0) exactly.
    p = SymmetricBlendedLogNormal(
            mu=0, scale_neg=.1, scale_norm=1.0, scale_pos=.1,
            transition_rate=1.0, norm_dominance=10.0, deadzone=1)
    kl = kl_mod.kl_divergence(p, dist.Normal(loc=jnp.array(0.0),
                                             scale=jnp.array(1.0)))
    assert jnp.all(jnp.isfinite(kl))
    assert float(kl) < 1e-6, kl


def test_kl_finite_and_positive():
    cases = [
        (1000, 100, .1),   # strongly positive, one-sided
        (-1000, 100, .1),  # strongly negative, one-sided
        (0.0, 100, 2.0),   # near zero, wide
        (0.5, 10, 1.0),
    ]
    for mu, rolloff, relerr in cases:
        p = SymmetricBlendedLogNormal.rolloff_relerr(
                mu=mu, rolloff=rolloff, relerr=relerr)
        q_mu = jnp.array([mu, mu - rolloff, mu + rolloff], dtype=jnp.float64)
        q_sigma = jnp.array([relerr * abs(mu) + 1, 10.0, 10.0])
        kl = kl_mod.kl_divergence(p, dist.Normal(q_mu, q_sigma))
        assert jnp.all(jnp.isfinite(kl)), (mu, kl)
        assert jnp.all(kl >= 0), (mu, kl)


def test_kl_converges_with_quadrature_order():
    p = SymmetricBlendedLogNormal.rolloff_relerr(
            mu=50, rolloff=5, relerr=.2)
    q_mu = jnp.array([30.0, 50.0, 70.0, 90.0])
    q_sigma = jnp.array([1.0, 12.0, 12.0, 120.0])
    q = dist.Normal(q_mu, q_sigma)
    kl_16 = _kl_sbln_to_distribution(p, q, n_quad=16)
    kl_32 = _kl_sbln_to_distribution(p, q, n_quad=32)
    kl_64 = _kl_sbln_to_distribution(p, q, n_quad=64)
    kl_128 = _kl_sbln_to_distribution(p, q, n_quad=128)
    assert bool(jnp.all(jnp.isfinite(jnp.stack([kl_32, kl_64, kl_128]))))
    assert jnp.max(jnp.abs(kl_64 - kl_128)) < 1e-11, (kl_64, kl_128)
    assert jnp.max(jnp.abs(kl_32 - kl_64)) < 1e-10, (kl_32, kl_64)
    assert jnp.max(jnp.abs(kl_16 - kl_32)) < 1e-8, (kl_16, kl_32)


def test_kl_agrees_with_monte_carlo():

    rng_key = jrandom.key(1234)
    p = SymmetricBlendedLogNormal.rolloff_relerr(
            mu=30, rolloff=3, relerr=.2)
    q_mu = jnp.array([15.0, 30.0, 45.0])
    q_sigma = jnp.array([16.0, 16.0, 16.0])

    kl_q = _kl_sbln_to_distribution(
            p,
            dist.Normal(q_mu, q_sigma),
            n_quad=128)

    x = p.sample(rng_key, sample_shape=(1_000_000,))
    log_p = p.log_prob(x)
    log_q = dist.Normal(q_mu[:, None], q_sigma[:, None]).log_prob(x)
    kl_mc = (log_p - log_q).mean(axis=1)

    for kl in [kl_q]:
        assert jnp.all(jnp.isfinite(kl)) and jnp.all(jnp.isfinite(kl_mc))
        assert jnp.max(jnp.abs(kl - kl_mc)) < 0.02, (kl, kl_mc)


def test_kl_agrees_with_monte_carlo_mixture():

    rng_key = jrandom.key(1234)
    p = SymmetricBlendedLogNormal.rolloff_relerr(
            mu=30, rolloff=3, relerr=.2)
    q_mu = jnp.array([15.0, 30.0, 45.0])
    q_sigma = jnp.array([16.0, 16.0, 16.0])

    kl_q = _kl_sbln_to_distribution(
            p,
            dist.MixtureSameFamily(
                mixing_distribution=dist.Categorical(jnp.array([1/3, 1/3, 1/3])),
                component_distribution=dist.Normal(q_mu, q_sigma)),
            n_quad=128)

    x = p.sample(rng_key, sample_shape=(1_000_000,))
    log_p = p.log_prob(x)
    M, = q_mu.shape
    log_q = dist.Normal(q_mu[:, None], q_sigma[:, None]).log_prob(x)
    log_q = jax.nn.logsumexp(log_q, axis=0) - jnp.log(M)
    kl_mc = (log_p - log_q).mean(axis=0)

    for kl in [kl_q]:
        assert jnp.all(jnp.isfinite(kl)) and jnp.all(jnp.isfinite(kl_mc))
        assert jnp.max(jnp.abs(kl - kl_mc)) < 0.02, (kl, kl_mc)
        assert 1.85 < kl < 1.86


def test_affine_dispatch():
    p1 = SymmetricBlendedLogNormal.rolloff_relerr(
            mu=jnp.array([1, 2, 3, 4]),
            rolloff=3, relerr=.2)
    p10 = dist.TransformedDistribution(
            p1, dist.transforms.AffineTransform(loc=0, scale=10))

    q1 = dist.Normal(3.0, 1.0)
    q10 = dist.Normal(30.0, 10.0)

    kl1 = dist.kl_divergence(p1, q1)
    kl10 = dist.kl_divergence(p10, q10)

    print(kl1)
    print(kl10)

    assert jnp.allclose(kl1, kl10)


def test_kl_divergence_shape_p_being_sbln_vec_q_being_normal():
    p = SymmetricBlendedLogNormal.rolloff_relerr(
            mu=jnp.array([10, 20, 30, 40.0]),
            rolloff=3.0, relerr=.2)
    q = dist.Normal(30.0, 1.0)

    kl_div = dist.kl_divergence(p, q)
    assert kl_div.shape == (4,)

    a, b, c, d = [float(e) for e in kl_div]

    assert a > b > c < d


def test_shape_understanding():
    p = dist.Normal(0, 1)
    assert p.shape() == ()
    assert p.batch_shape == ()
    assert p.event_shape == ()

    p = dist.Normal(jnp.array([0]), 1)
    assert p.shape() == (1,)
    assert p.batch_shape == (1,)
    assert p.event_shape == ()

    p = dist.Normal(jnp.array([0, 0]), 1)
    assert p.shape() == (2,)
    assert p.batch_shape == (2,)
    assert p.event_shape == ()


def test_int_basic_indexing():
    p = SymmetricBlendedLogNormal.rolloff_relerr(
            mu=jnp.array([10, 20, 30, 40]),
            rolloff=3, relerr=.2)
    p0 = p[0]
    p3 = p[3]

    try:
        p[4]
        assert 0
    except IndexError:
        pass

    p3alt = p[-1]

    assert p0.mu == 10
    assert p3.mu == 40
    assert p3alt.mu == 40


def test_kl_nonneg():
    q_mu = [10.14661300232257, 11.091665720655804, 8.741041196080243,
            9.086310483849784, 12.137245075905135, 11.552401259100826,
            10.255473063144867, 11.909952392781646, 10.147361969184242,
            10.584389298979003, 10.285238925478174, 13.088991232234287,
            8.7412624473513, 10.221846887950637, 12.126695669191763,
            7.871820928945238, 7.876664035777649, 10.577628428918223,
            9.93099241956736, 8.574242158833432]
    q_sigma = [47.119791357055426, 66.54331186702005, 48.204216473720045,
               48.49567369527124, 56.83982891430668, 58.58545969743084,
               48.28049389305533, 57.00852090228672, 80.39281988335647,
               95.46958615766884, 97.66414495378456, 139.1299193575972,
               30.37063598453317, 115.7173068931157, 50.56250121041862,
               58.90269895388872, 66.14491931415905, 49.38594205502274,
               59.42183291737354, 58.661937495275765]

    p = SymmetricBlendedLogNormal(
        mu=11.731597900390625,
        scale_neg=2.3606059551239014,
        scale_norm=0.027693679556250572,
        scale_pos=2.3606059551239014,
        transition_rate=852.3988037109375,
        norm_dominance=10.0,
        deadzone=0.0011731598060578108,
        )
    for n_quad in [16, 32, 64, 128]:
        kl = _kl_sbln_to_distribution(
                p,
                dist.MixtureSameFamily(
                    mixing_distribution=dist.Categorical(logits=jnp.zeros(10)),
                    component_distribution=dist.Normal(jnp.array(q_mu)[:10], jnp.array(q_sigma)[:10])),
                n_quad=n_quad)
        assert 5.04 < kl < 5.053


def test_only_positive_support_support_and_params():
    p = SymmetricBlendedLogNormal(
            mu=1.0, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)
    assert p.only_positive_support is True
    assert p.support == dist.constraints.greater_than_eq(0.0)

    p_real = SymmetricBlendedLogNormal(
            mu=1.0, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=False)
    assert p_real.only_positive_support is False
    assert p_real.support == dist.constraints.real

    # indexing preserves static aux field
    p_vec = SymmetricBlendedLogNormal(
            mu=jnp.array([1.0, 2.0]), scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)
    assert p_vec[0].only_positive_support is True

    leaves, treedef = jax.tree_util.tree_flatten(p)
    p2 = jax.tree_util.tree_unflatten(treedef, leaves)
    assert p2.only_positive_support is True


def test_only_positive_support_no_negative_mass():
    p = SymmetricBlendedLogNormal(
            mu=1.0, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True,
            validate_args=False)  # we know they're going to be invalid
    samples = p.sample(jrandom.key(0), sample_shape=(100_000,))
    assert bool(jnp.all(samples >= 0))
    assert float(p.log_prob(jnp.array(-1.0))) == float('-inf')
    assert bool(jnp.all(jnp.isneginf(p.log_prob(jnp.array([-1.0, -0.1, -1e-6])))))

    weights = jnp.exp(p._get_log_weights())
    assert float(weights[0]) == 0.0
    assert jnp.allclose(jnp.sum(weights), 1.0)


def test_only_positive_support_mean_variance_match_monte_carlo():
    p = SymmetricBlendedLogNormal(
            mu=1.0, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)
    samples = p.sample(jrandom.key(1), sample_shape=(500_000,))
    mc_mean = jnp.mean(samples)
    mc_var = jnp.var(samples)
    assert jnp.isfinite(p.mean)
    assert jnp.isfinite(p.variance)
    assert float(p.mean) >= 0
    assert float(p.variance) >= 0
    assert float(jnp.abs(p.mean - mc_mean)) < 5e-3, (p.mean, mc_mean)
    assert float(jnp.abs(p.variance - mc_var)) < 5e-3, (p.variance, mc_var)


def test_only_positive_support_negative_mu_interpreted_by_magnitude():
    # Negative mu is interpreted by magnitude on the positive side for the
    # lognormal component location; weight gating still follows mu/deadzone.
    p_neg = SymmetricBlendedLogNormal(
            mu=-1.5, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)
    samples = p_neg.sample(jrandom.key(2), sample_shape=(100_000,))
    assert bool(jnp.all(samples >= 0))
    assert jnp.isfinite(p_neg.mean)
    assert jnp.isfinite(p_neg.variance)
    assert float(p_neg.mean) >= 0
    assert float(p_neg.variance) >= 0
    # Active lognormal mu uses abs(mu) with positive scale.
    p_pos = SymmetricBlendedLogNormal(
            mu=1.5, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)
    assert jnp.allclose(p_neg._active_lognormal_mu(), p_pos._active_lognormal_mu())


def test_kl_only_positive_support_matches_monte_carlo_truncated_normal():
    p = SymmetricBlendedLogNormal(
            mu=1.0, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)
    q = dist.TruncatedNormal(loc=1.0, scale=0.35, low=0.0)
    kl_q = dist.kl_divergence(p, q)
    samples = p.sample(jrandom.key(3), sample_shape=(300_000,))
    kl_mc = jnp.mean(p.log_prob(samples) - q.log_prob(samples))
    assert jnp.isfinite(kl_q)
    assert float(kl_q) >= 0
    assert float(jnp.abs(kl_q - kl_mc)) < 0.02, (kl_q, kl_mc)


def test_kl_only_positive_support_matches_monte_carlo_gamma():
    p = SymmetricBlendedLogNormal(
            mu=2.0, scale_neg=.1, scale_norm=.4, scale_pos=.2,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)
    q = dist.Gamma(concentration=8.0, rate=4.0)
    kl_q = dist.kl_divergence(p, q)
    samples = p.sample(jrandom.key(4), sample_shape=(300_000,))
    kl_mc = jnp.mean(p.log_prob(samples) - q.log_prob(samples))
    assert jnp.isfinite(kl_q)
    assert float(kl_q) >= 0
    assert float(jnp.abs(kl_q - kl_mc)) < 0.03, (kl_q, kl_mc)


def test_kl_only_positive_support_batched_q_mixture_semantics():
    # scalar p
    p = SymmetricBlendedLogNormal(
            mu=1.0, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)
    # q: vector of truncated
    loc = jnp.array([0.8, 1.0, 1.2, 1.4], dtype=jnp.float64)
    scale = jnp.array([0.2, 0.25, 0.3, 0.35], dtype=jnp.float64)
    qv = dist.TruncatedNormal(loc=loc, scale=scale, low=0.0)
    kl_qv = dist.kl_divergence(p, qv)
    assert kl_qv.shape == (4,)
    assert jnp.all(jnp.isfinite(kl_qv))

    qm = LeftTruncatedMixtureSameFamily(
            dist.MixtureSameFamily(
                mixing_distribution=dist.Categorical(
                    probs=jnp.full(fill_value=1.0 / 4, shape=(4,))),
                component_distribution=dist.Normal(loc=loc, scale=scale)),
            low=0.0)
    kl_qm = dist.kl_divergence(p, qm)
    assert kl_qm.shape == ()

    samples = p.sample(jrandom.key(5), sample_shape=(200_000,))
    log_p = p.log_prob(samples)
    log_q_components = jax.vmap(lambda x: qv.log_prob(x))(samples)
    log_q_mix = jax.nn.logsumexp(log_q_components, axis=1) - jnp.log(loc.shape[0])
    kl_mc = jnp.mean(log_p - log_q_mix)
    assert jnp.isfinite(kl_qm)
    assert float(kl_qm) >= 0
    assert float(jnp.abs(kl_qm - kl_mc)) < 0.03, (kl_qm, kl_mc)


def test_kl_real_support_p_positive_support_q_is_inf():
    # P has real support (negative component active); Q is positive-only.
    p = SymmetricBlendedLogNormal(
            mu=-1.0, scale_neg=.2, scale_norm=.3, scale_pos=.2,
            transition_rate=10.0, norm_dominance=1.0, deadzone=.1,
            only_positive_support=False)
    assert float(jnp.exp(p._get_log_weights())[0]) > 0
    q = dist.TruncatedNormal(loc=0.5, scale=0.3, low=0.0)
    kl_q = dist.kl_divergence(p, q)
    assert bool(jnp.isinf(kl_q)), kl_q


def test_kl_dispatches_for_positive_support_distributions():
    p = SymmetricBlendedLogNormal(
            mu=1.0, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)

    qn = dist.Normal(1.0, 0.4)
    kl_n = dist.kl_divergence(p, qn)
    kl_n_ref = _kl_sbln_to_distribution(
            p,
            dist.Normal(1.0, 0.4),
            n_quad=32)
    assert jnp.isfinite(kl_n)
    assert float(kl_n) >= 0
    assert jnp.allclose(kl_n, kl_n_ref, atol=1e-6)

    qt = dist.TruncatedNormal(loc=1.0, scale=0.4, low=0.0)
    kl_t = dist.kl_divergence(p, qt)
    assert jnp.isfinite(kl_t)
    assert float(kl_t) >= 0

    qg = dist.Gamma(4.0, 4.0)
    kl_g = dist.kl_divergence(p, qg)
    assert jnp.isfinite(kl_g)
    assert float(kl_g) >= 0


def test_only_positive_support_kl_converges_with_n_quad():
    p = SymmetricBlendedLogNormal(
            mu=1.0, scale_neg=.1, scale_norm=.3, scale_pos=.1,
            transition_rate=10.0, norm_dominance=10.0, deadzone=.1,
            only_positive_support=True)
    q = dist.TruncatedNormal(loc=1.0, scale=0.35, low=0.0)
    # use internal quadrature through dispatch path by constructing fresh dists
    # (dispatch has fixed n_quad=32); check direct helper for convergence.
    from .symmetric_blended_lognormal import _kl_sbln_to_distribution
    k16 = _kl_sbln_to_distribution(p, q, n_quad=16)
    k32 = _kl_sbln_to_distribution(p, q, n_quad=32)
    k64 = _kl_sbln_to_distribution(p, q, n_quad=64)
    k128 = _kl_sbln_to_distribution(p, q, n_quad=128)
    assert bool(jnp.all(jnp.isfinite(jnp.stack([k16, k32, k64, k128]))))
    assert float(jnp.abs(k64 - k128)) < 5e-4, (k64, k128)
    assert float(jnp.abs(k32 - k64)) < 5e-4, (k32, k64)


def test_ideal_call_from_prenir():
    n_mcmc = 123
    model_years = jnp.arange(1990, 1990 + 61)
    model_idx_of_prediction_year = 34

    pred_dist = dist.LeftTruncatedDistribution(
            dist.Normal(loc=jnp.ones((61, n_mcmc)), scale=jnp.ones((61, n_mcmc))),
            low=0)

    def _slice_param(x):
        if hasattr(x, 'ndim') and x.ndim > 0 and x.shape[0] == model_years.shape[0]:
            return x[model_idx_of_prediction_year]
        return x
    base_year = jax.tree_util.tree_map(_slice_param, pred_dist.base_dist)
    base_year._batch_shape = pred_dist.batch_shape[1:]
    print('base_year batch shape', base_year.batch_shape)

    mix_year = dist.MixtureSameFamily(
            mixing_distribution=dist.Categorical(
                probs=jnp.full(fill_value=1.0 / n_mcmc,
                               shape=(n_mcmc,))),
            component_distribution=base_year)
    print('mix_year batch shape', mix_year.batch_shape)

    # low's shape has been expanded to match pred_dist.shape by numpyro
    # but we're counting on it broadcasting on the first dimension (years)
    # and on the last dimension (mcmc samples)
    assert pred_dist.low.shape[0] == 1
    assert pred_dist.low.shape[-1] == 1
    pred_year = LeftTruncatedMixtureSameFamily(
            base_dist=mix_year,
            low=pred_dist.low[0, ..., 0])
    print('pred_year batch shape', pred_year.batch_shape)

    nir_year = SymmetricBlendedLogNormal(
            mu=1.0,
            scale_neg=.1,
            scale_norm=.3,
            scale_pos=.1,
            transition_rate=10.0,
            norm_dominance=10.0,
            deadzone=.1,
            only_positive_support=False)
    assert nir_year.shape() == ()
    kl = kl_mod.kl_divergence(nir_year, pred_year)
    assert kl.shape == ()
