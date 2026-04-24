from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple, Union, Optional
import itertools

import numpy as np

import jax
import jax.numpy as jnp
import jax.lax.linalg as linalg
from jax import lax

Array = jnp.ndarray


# ----------------------- Natural cubic spline utilities ----------------------- #

def _natural_cubic_spline_coeffs(t, x_lastdim_len):
    """Compute natural cubic spline coefficients.
    
    Parameters
    ----------
    t : Array, shape (length,)
        Knot points.
    x_lastdim_len : Array, shape (..., length)
        Values at knot points.
        
    Returns
    -------
    Tuple of Arrays
        (a, b, two_c, three_d) each with shape (..., length-1).
    """
    x = x_lastdim_len
    length = x.shape[-1]

    time_diffs = t[1:] - t[:-1]  # (L-1,)
    inv_dt = 1.0 / time_diffs  # (L-1,)
    inv_dt2 = inv_dt ** 2

    three_dx = 3.0 * (x[..., 1:] - x[..., :-1])  # (..., L-1)
    six_dx = 2.0 * three_dx  # (..., L-1)
    scaled = three_dx * inv_dt2  # (..., L-1)

    # Build tridiagonal system for knot derivatives (size L)
    L = length
    diag = jnp.zeros((L,), dtype=x.dtype)
    diag = diag.at[:-1].set(inv_dt)
    diag = diag.at[-1].set(0.0)
    diag = diag.at[1:].add(inv_dt)
    diag = 2.0 * diag  # (L,)

    rhs = jnp.zeros_like(x)
    rhs = rhs.at[..., :-1].set(scaled)
    rhs = rhs.at[..., -1].set(0.0)
    rhs = rhs.at[..., 1:].add(scaled)  # (..., L)

    # Solve tridiagonal system for knot derivatives
    # Note: lower == upper == inv_dt (length L-1)
    dl = jnp.pad(inv_dt, (1, 0))  # prepend one zero
    du = jnp.pad(inv_dt, (0, 1))  # append one zero
    
    dl = jnp.broadcast_to(dl, jnp.broadcast_shapes(dl.shape, rhs.shape[:-1] + (dl.shape[-1],)))
    diag = jnp.broadcast_to(diag, jnp.broadcast_shapes(diag.shape, rhs.shape[:-1] + (diag.shape[-1],)))
    du = jnp.broadcast_to(du, jnp.broadcast_shapes(du.shape, rhs.shape[:-1] + (du.shape[-1],)))
    
    rhs = rhs[..., None]
    knot_derivs = linalg.tridiagonal_solve(dl=dl, d=diag, du=du, b=rhs)[..., 0]  # (..., L)
    
    a = x[..., :-1]
    b = knot_derivs[..., :-1]
    two_c = (six_dx * inv_dt - 4.0 * knot_derivs[..., :-1] - 2.0 * knot_derivs[..., 1:]) * inv_dt
    three_d = (-six_dx * inv_dt + 3.0 * (knot_derivs[..., :-1] + knot_derivs[..., 1:])) * inv_dt2
    
    return a, b, two_c, three_d


def natural_cubic_spline_coeffs(t, x):
    """Compute natural cubic spline coefficients (JAX version).

    Parameters
    ----------
    t : Array, shape (length,)
        Strictly increasing knot points (float32/float64).
    x : Array, shape (..., length, channels)
        Values at knot points; may include NaNs.

    Returns
    -------
    Tuple of Arrays
        (t, a, b, c, d) with shapes:
        a, b, c, d: (..., length-1, channels)
    """
    # Transpose to put channels as "batch" for solver: (..., channels, length)
    x_T = jnp.swapaxes(x, -1, -2)

    a, b, two_c, three_d = _natural_cubic_spline_coeffs(t, x_T)

    # Back to (..., length-1, channels)
    a = jnp.swapaxes(a, -1, -2)
    b = jnp.swapaxes(b, -1, -2)
    c = jnp.swapaxes(two_c, -1, -2) / 2.0
    d = jnp.swapaxes(three_d, -1, -2) / 3.0
    return t, a, b, c, d


# ----------------------- Natural cubic spline class ----------------------- #

class NaturalCubicSpline:
    """JAX-friendly natural cubic spline evaluator.
    
    Pure functions with JIT compilation support for efficient spline evaluation.

    Parameters
    ----------
    knots : Array
        Knot points for the spline.

    Examples
    --------
    >>> t = jnp.linspace(0., 1., 7)
    >>> key = jax.random.PRNGKey(0)
    >>> x = jax.random.normal(key, (2, 1, 7, 3))  # (batch..., length, channels)
    >>> spline = NaturalCubicSpline(t)
    >>> pt = jnp.array(0.4)
    >>> y = spline.evaluate(pt, x)  # (2, 1, 3)
    >>> pts = jnp.array([0.4, 0.5])
    >>> ygrid = spline.evaluate(pts, x)  # (2, 1, 2, 3)
    """
    
    def __init__(self, knots):
        self._t = knots
        self._buffered = False
        self._buff_frac = None
        self._buff_idx = None

    # ----------------------- Internal utilities ----------------------- #
    
    def _interpret_t(self, t):
        """Map arbitrary t(s) to interval index and fractional offset.
        
        Parameters
        ----------
        t : Array, shape [...]
            Evaluation points.
            
        Returns
        -------
        Tuple of Arrays
            (fractional_part, index) where:
            - fractional_part: [...] fractional offset within interval
            - index: [...] int indices in [0, maxlen]
        """
        maxlen = self._t.shape[-1] - 1
        # searchsorted(..., side='right') - 1 mimics bucketize(...) - 1
        idx = jnp.searchsorted(self._t, t, side='right') - 1
        idx = jnp.clip(idx, 0, maxlen-1)
        frac = t - self._t[idx]
        return frac, idx
    
    def buffer_frac_idx(self, t):
        """Precompute fractional part and index for t.
        
        Parameters
        ----------
        t : Array, shape [...]
            Evaluation points to precompute for.
            
        Returns
        -------
        Tuple of Arrays
            (fractional_part, index) - cached for future evaluate() calls.
        """
        frac, idx = self._interpret_t(t)
        self._buffered = True
        self._buff_frac = frac
        self._buff_idx = idx
        return frac, idx

    # ----------------------- Core evaluation methods ----------------------- #

    def evaluate(self, x, b):
        """Evaluate spline at x.
        
        Parameters
        ----------
        x : Array, shape [...]
            Evaluation points.
        b : Array, shape (..., length, channels)
            Control point values.
            
        Returns
        -------
        Array, shape (..., channels)
            Evaluated spline values.
        """
        t, a, b_coeff, c, d = natural_cubic_spline_coeffs(self._t, b)
        
        if self._buffered:
            frac = self._buff_frac
            idx = self._buff_idx
        else:
            frac, idx = self._interpret_t(x)
        
        
        # Using take_along_axis for JIT compatibility
        frac = jnp.expand_dims(frac, axis=-1)
        idx_exp = jnp.expand_dims(idx, axis=-1)
        c_take = jnp.take_along_axis(c, idx_exp, axis=-2)
        d_take = jnp.take_along_axis(d, idx_exp, axis=-2)
        b_take = jnp.take_along_axis(b_coeff, idx_exp, axis=-2)
        a_take = jnp.take_along_axis(a, idx_exp, axis=-2)
        inner = c_take + d_take * frac
        inner = b_take + inner * frac
        return a_take + inner * frac
        
        # frac = jnp.expand_dims(frac, axis=-1)
        # inner = c[..., idx, :] + d[..., idx, :] * frac
        # inner = b_coeff[..., idx, :] + inner * frac
        # return a[..., idx, :] + inner * frac

    def derivative(self, x, b, order=1):
        """Evaluate derivative at x (order 1 or 2).
        
        Parameters
        ----------
        x : Array, shape [...]
            Evaluation points.
        b : Array, shape (..., length, channels)
            Control point values.
        order : int
            Derivative order (1 or 2).
            
        Returns
        -------
        Array, shape (..., channels)
            Derivative values.
        """
        t, a, b_coeff, c, d = natural_cubic_spline_coeffs(self._t, b)
        if self._buffered:
            frac = self._buff_frac
            idx = self._buff_idx
        else:
            frac, idx = self._interpret_t(x)
            
        frac = jnp.expand_dims(frac, axis=-1)
        idx_exp = jnp.expand_dims(idx, axis=-1)
        
        c_take = jnp.take_along_axis(c, idx_exp, axis=-2)
        d_take = jnp.take_along_axis(d, idx_exp, axis=-2)
        b_take = jnp.take_along_axis(b_coeff, idx_exp, axis=-2)
        
        
        def first(_):
            inner = 2.0 * c_take + 3.0 * d_take * frac
            return b_take + inner * frac

        def second(_):
            return 2.0 * c_take + 6.0 * d_take * frac
        return lax.switch(jnp.asarray(order == 1, dtype=jnp.int32),
                          (second, first),
                          operand=None)
