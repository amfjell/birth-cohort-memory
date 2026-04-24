# skew_normal.py
from typing import Tuple

import jax.numpy as jnp
from jax import random
from jax.scipy.stats import norm

from numpyro.distributions import Distribution, constraints
from numpyro.distributions.util import promote_shapes


import jax
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


from jax.scipy.special import gammaln, logsumexp
from jax.nn import softplus

import matplotlib.pyplot as plt

class SkewNormal(Distribution):
    """
    Azzalini Skew-Normal distribution for NumPyro.

    Parameters
    ----------
    loc : array-like
        Location parameter ξ (real).
    scale : array-like
        Scale parameter ω (positive).
    skew : array-like
        Skewness parameter α (real). α=0 reduces to Normal(loc, scale).

    Notes
    -----
    PDF:  f(x) = (2/ω) φ(z) Φ(α z),  where z = (x-ξ)/ω,
          φ = standard normal pdf, Φ = standard normal cdf.

    Reparameterization used for sampling (exact):
        δ = α / sqrt(1 + α^2)
        X = ξ + ω [ δ |U0| + sqrt(1-δ^2) U1 ],  with U0, U1 ~ N(0,1) iid.

    This class supports broadcasting across loc/scale/skew.
    """
    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "skew": constraints.real,
    }
    support = constraints.real
    reparametrized_params = ["loc", "scale", "skew"]

    def __init__(self, loc=0.0, scale=1.0, skew=0.0, validate_args=None):
        self.loc, self.scale, self.skew = promote_shapes(loc, scale, skew)
        batch_shape = jnp.broadcast_shapes(
            jnp.shape(self.loc), jnp.shape(self.scale), jnp.shape(self.skew)
        )
        super().__init__(batch_shape=batch_shape, event_shape=(), validate_args=validate_args)

    @property
    def mean(self):
        delta = self.skew / jnp.sqrt(1.0 + self.skew**2)
        return self.loc + self.scale * delta * jnp.sqrt(2.0 / jnp.pi)

    @property
    def variance(self):
        delta = self.skew / jnp.sqrt(1.0 + self.skew**2)
        return self.scale**2 * (1.0 - (2.0 * delta**2) / jnp.pi)

    def sample(self, key, sample_shape: Tuple[int, ...] = ()):
        key0, key1 = random.split(key)
        u0 = random.normal(key0, shape=sample_shape + self.batch_shape)
        u1 = random.normal(key1, shape=sample_shape + self.batch_shape)
        delta = self.skew / jnp.sqrt(1.0 + self.skew**2)
        z = delta * jnp.abs(u0) + jnp.sqrt(1.0 - delta**2) * u1
        return self.loc + self.scale * z

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        # standardize
        z = (value - self.loc) / self.scale
        # log pdf: log(2) - log(scale) + log φ(z) + log Φ(α z)
        return (
            jnp.log(2.0)
            - jnp.log(self.scale)
            + norm.logpdf(z)
            + norm.logcdf(self.skew * z)
        )




class COMBinomial(Distribution):
    """
    Conway–Maxwell–Binomial distribution with mode parameterization.

    Parameters
    ----------
    total_count : int or array of ints >= 0
        Number of trials n.
    mode : int or array of ints in [1, n], optional
        Mode of the distribution. Mutually exclusive with probs.
    probs : array in (0,1), optional
        Success probability. Mutually exclusive with mode.
    nu : positive real (>0)
        Dispersion parameter. nu>1 => underdispersion (tighter than Binomial);
        nu<1 => overdispersion; nu=1 => Binomial.

    Support
    -------
    {0, 1, ..., total_count}

    Notes
    -----
    pmf(k) ∝ [C(n, k)]**nu * p**k * (1-p)**(n-k)
    Z(n, p, nu) = sum_{k=0}^n [C(n, k)]**nu * p**k * (1-p)**(n-k)
    When nu=1, Z=1 (binomial theorem) and the distribution reduces to Binomial.

    If mode is given, probs is computed as:
        probs = 1 / (1 + (((n+1)/mode) - 1) ** nu)
    """

    arg_constraints = {
        "total_count": constraints.nonnegative_integer,
        "probs": constraints.unit_interval,
        "mode": constraints.nonnegative_integer,
        "nu": constraints.positive,
    }
    support = constraints.nonnegative_integer


    def __init__(self, total_count, probs=None, mode=None, nu=1.0, validate_args=None):
        if (probs is None) == (mode is None):
            raise ValueError("Specify exactly one of `probs` or `mode`.")
        self.total_count = int(total_count)
        self.nu = jnp.asarray(nu)

        if probs is not None:
            self.probs = jnp.asarray(probs)
        else:
            # mode is given, compute probs
            mode = jnp.asarray(mode)
            n = self.total_count
            nu = self.nu
            # Avoid division by zero for mode=0
            mode_safe = jnp.where(mode == 0, 1, mode)
            self.probs = 1.0 / (1.0 + (((n + 1.0) / mode_safe) - 1.0) ** nu)
            # For mode=0, set probs=0
            self.probs = jnp.where(mode == 0, 0.0, self.probs)

        # Promote shapes / establish batch shape
        self.probs, self.nu = promote_shapes(
            self.probs, self.nu
        )

        # Event is scalar discrete
        batch_shape = jnp.broadcast_shapes(
            jnp.shape(self.probs), jnp.shape(self.nu)
        )
        super().__init__(batch_shape=batch_shape, event_shape=(), validate_args=validate_args)

    @constraints.dependent_property(is_discrete=True)
    def support(self):
        # integer interval [0, n] with n possibly batched
        return constraints.integer_interval(jnp.zeros_like(self.total_count), self.total_count)

    def _log_binom_coeff(self, n, k):
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

    
    def _k_grid_logits(self):
        """
        Build logits over k=0..max_n for each batch element:
          L(k) = nu * log C(n,k) + k*logit - n*softplus(logit)
        Mask out k>n with -inf so logsumexp works for heterogeneous n.
        Returns
        -------
        logits_k : array with shape batch_shape + (max_n+1,)
        """
        
        n = self.total_count
        p = self.probs
        nu = self.nu

        ks = jnp.arange(n + 1)  # (max_n+1,)

        # Shape utilities
        expand = lambda x: jnp.expand_dims(x, axis=-1)

        lchoose = self._log_binom_coeff(expand(n), ks)  # batch... x K

        # log p^k (1-p)^(n-k)
        log_pmf = nu * lchoose + ks * jnp.log(expand(p)) + (expand(n) - ks) * jnp.log1p(-expand(p))

        # Mask ks > n
        mask = ks <= jnp.expand_dims(n, -1)
        log_pmf = jnp.where(mask, log_pmf, -jnp.inf)
        return log_pmf

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        x = jnp.asarray(value)

        n = self.total_count
        p = self.probs
        nu = self.nu

        # Numerator: nu*logC(n,x) + x*log(p) + (n-x)*log(1-p)
        lnum = nu * self._log_binom_coeff(n, x) + x * jnp.log(p) + (n - x) * jnp.log1p(-p)

        # Denominator: log Z via logsumexp over k-grid
        logits_k = self._k_grid_logits()
        logZ = logsumexp(logits_k, axis=-1)  # shape: batch

        # Broadcast logZ to x shape
        logZ = jnp.broadcast_to(logZ, jnp.shape(lnum))

        return lnum - logZ

    def sample(self, key, sample_shape=()):
        """
        Sampling via categorical over support {0..n} with logits proportional to the pmf (works well for small/moderate n).
        """
        logits_k = self._k_grid_logits()  # batch... x K
        k = random.categorical(key, logits=logits_k, axis=-1, shape=sample_shape + self.batch_shape)
        return k

    @property
    def mean(self):
        # No closed form in general.
        return jnp.full(self.batch_shape, jnp.nan)

    @property
    def variance(self):
        # No closed form in general.
        return jnp.full(self.batch_shape, jnp.nan)
