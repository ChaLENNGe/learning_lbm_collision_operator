"""Neural collision operator in JAX for population-space training.

A per-node MLP maps density-normalized pre-collision populations to
post-collision populations (task01's setup: no biases, he_uniform init,
softmax output on the normalized populations, RMSRE loss on f). Instead of
task01's D4-symmetry averaging, exact conservation of density and momentum is
enforced by a closed-form orthogonal projection of the predicted change df
onto the space with zero density/momentum moments:

    df' = df - (1/Q) sum_q df  -  sum_a (sum_q df c_qa / sum_q c_qa^2) c_qa

(the cross moments vanish for D2Q9/D3Q19: sum c = 0 and sum c_a c_b = const I,
so the Gram matrix of {1, c_x, c_y(, c_z)} is diagonal). Parameters are pytrees
passed explicitly through every function, so the operator is trainable both
offline (supervised on (f_pre, f_post) pairs) and through a differentiable
rollout (stbench.diff_lbm).

Population layout follows XLB: f has shape (Q, *grid); the velocity table c
(Q, d) must be in the SAME ordering as f (pass the XLB ordering when working
on XLB fields).
"""
import jax
import jax.numpy as jnp
import numpy as np


def init_params(key, Q=9, hidden=(50, 50, 50)):
    """He-uniform MLP weights (no biases), layer sizes Q -> hidden... -> Q."""
    sizes = (Q, *hidden, Q)
    params = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        key, sub = jax.random.split(key)
        limit = np.sqrt(6.0 / n_in)
        params.append(jax.random.uniform(sub, (n_in, n_out),
                                         minval=-limit, maxval=limit,
                                         dtype=jnp.float64))
    return params


def mlp(params, x):
    """x: (..., Q) normalized populations -> (..., Q) softmax outputs."""
    h = x
    for W in params[:-1]:
        h = jax.nn.relu(h @ W)
    return jax.nn.softmax(h @ params[-1], axis=-1)


def conservation_projection(df, c):
    """Project the population change df (Q, ...) so that its density and
    momentum moments vanish exactly. c: (Q, d) velocity table (same ordering
    as the leading axis of df)."""
    Q = c.shape[0]
    cf = jnp.asarray(c, dtype=df.dtype)                     # (Q, d)
    df = df - jnp.sum(df, axis=0, keepdims=True) / Q
    inv_norm = 1.0 / jnp.sum(cf ** 2, axis=0)               # (d,)
    for a in range(c.shape[1]):
        mom = jnp.tensordot(cf[:, a], df, axes=(0, 0))      # (...,)
        df = df - (inv_norm[a] * mom)[None, ...] * cf[:, a].reshape(
            (Q,) + (1,) * (df.ndim - 1))
    return df


def nn_collide(params, f, c):
    """Neural collision on an XLB-layout field f (Q, *grid): density-normalize,
    apply the shared MLP per node, rescale, and project to exact rho/u
    conservation. Differentiable in params and f."""
    rho = jnp.sum(f, axis=0, keepdims=True)                 # (1, *grid)
    x = jnp.moveaxis(f / rho, 0, -1)                        # (*grid, Q)
    y = jnp.moveaxis(mlp(params, x), -1, 0)                 # (Q, *grid)
    df = rho * y - f
    return f + conservation_projection(df, c)


def rmsre(f_true, f_pred, axis=0, eps=1e-8):
    """Root-mean-square relative error over the population axis (task01's
    loss), averaged over everything else."""
    r = (f_true - f_pred) / (f_true + eps)
    return jnp.mean(jnp.sqrt(jnp.mean(r ** 2, axis=axis)))
