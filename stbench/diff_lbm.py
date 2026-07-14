"""Differentiable Schäfer-Turek LBM pipeline built from XLB operators.

XLB's IncompressibleNavierStokesStepper jits with `self` static, so anything
stored on an operator object is a baked constant — training parameters must
instead flow through the computation as traced arguments. This module
re-composes the stepper's OWN operator instances (stream, boundary
conditions, macroscopic, equilibrium, collision) into a pure function

    step(params, f) -> f'

with a pluggable collision operator, mirroring the pull-scheme order
(stream -> streaming BCs -> moments -> collide) exactly. With the BGK plug-in
this reproduces the XLB stepper bit-for-bit (verified), so the neural plug-in
(stbench.collision_nn) inherits a validated surrounding pipeline, and
jax.grad flows through whole rollouts.
"""
import jax
import jax.numpy as jnp
import numpy as np


def make_step(sim, collide_fn):
    """Pure step function from an XLBSetup.

    collide_fn(params, f_post_stream, feq, rho, u) -> f_post_collision.
    Returns step(params, f) suitable for jax.jit / jax.grad.
    """
    from xlb.operator.boundary_condition.boundary_condition import (
        ImplementationStep)

    stepper = sim.stepper
    bcs = list(stepper.boundary_conditions)
    bc_mask, missing_mask = sim.bc_mask, sim.missing_mask

    def step(params, f):
        f_post_stream = stepper.stream(f)
        for bc in bcs:
            if bc.implementation_step == ImplementationStep.STREAMING:
                f_post_stream = bc(f, f_post_stream, bc_mask, missing_mask)

        rho, u = stepper.macroscopic(f_post_stream)
        feq = stepper.equilibrium(rho, u)
        f_post_collision = collide_fn(params, f_post_stream, feq, rho, u)

        for bc in bcs:
            f_post_collision = bc.update_bc_auxilary_data(
                f_post_stream, f_post_collision, bc_mask, missing_mask)
            if bc.implementation_step == ImplementationStep.COLLISION:
                f_post_collision = bc(f_post_stream, f_post_collision,
                                      bc_mask, missing_mask)
        return f_post_collision

    return step


def bgk_collide_fn(sim):
    """XLB's own BGK collision as a collide_fn (params ignored)."""
    stepper, omega = sim.stepper, sim.omega

    def collide(params, f, feq, rho, u):
        return stepper.collision(f, feq, rho, u, omega)

    return collide


def nn_collide_fn(sim):
    """Neural collision plug-in; the velocity table is XLB's ordering, which
    matches the layout of f."""
    from stbench.collision_nn import nn_collide

    c_xlb = np.asarray(sim.velocity_set.c).T          # (Q, d)

    def collide(params, f, feq, rho, u):
        return nn_collide(params, f, c_xlb)

    return collide


def rollout(step, params, f0, n_steps):
    """n_steps of `step` via lax.scan; returns the (n_steps, Q, *grid)
    trajectory (differentiable in params and f0)."""

    def body(f, _):
        f_next = step(params, f)
        return f_next, f_next

    _, traj = jax.lax.scan(body, f0, None, length=n_steps)
    return traj


def interior_indices(geo):
    """Flat indices of nodes where a trajectory loss is meaningful: fluid
    nodes excluding the BC-managed inlet/outlet planes."""
    mask = geo.fluid & ~geo.inlet & ~geo.outlet
    return tuple(jnp.asarray(w) for w in np.where(mask))


def make_trajectory_loss(sim, step, f_ref_traj):
    """RMSRE population loss of a params-rollout against a reference
    trajectory, restricted to interior fluid nodes."""
    from stbench.collision_nn import rmsre

    idx = interior_indices(sim.geo)
    n_steps = f_ref_traj.shape[0]
    ref = f_ref_traj[(slice(None), slice(None), *idx)]    # (n, Q, n_nodes)

    def loss(params, f0):
        traj = rollout(step, params, f0, n_steps)
        pred = traj[(slice(None), slice(None), *idx)]
        return rmsre(ref, pred, axis=1)

    return loss
