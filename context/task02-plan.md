# Goal

Build a lattice Boltzmann simulator of the Schäfer–Turek flow-around-a-cylinder
benchmark that generates training data.

- Supports **2D and 3D** (benchmark cases 2D-1, 2D-2, 3D-1Z, 3D-2Z).
- Two implementations: **pure Python (numpy)** and **XLB** (Autodesk's JAX/Warp LBM
  library) → 4 backend×dimension combinations for data generation.
- Exported data must contain the benchmark quantities — **drag coefficient cD, lift
  coefficient cL, pressure difference ΔP, Strouhal number St** — as time series, plus
  **every available field quantity** (density/pressure, velocity, and the raw
  distribution functions f), with enough metadata that cD/cL/ΔP/St can be
  **reconstructed from the fields alone**. A reconstruction script proves it.
- One git commit per bite-size logic component, for educational purposes.

# The benchmark (Schäfer & Turek 1996, NNFM 48)

Incompressible flow in a channel past a slightly off-center circular cylinder,
ρ = 1 kg/m³, ν = 1e-3 m²/s, D = 0.1 m.

| case  | dim | domain           | cylinder center | Um   | Ū       | Re  | regime   |
|-------|-----|------------------|-----------------|------|---------|-----|----------|
| 2D-1  | 2   | 2.2 × 0.41       | (0.20, 0.20)    | 0.3  | 2/3·Um  | 20  | steady   |
| 2D-2  | 2   | 2.2 × 0.41       | (0.20, 0.20)    | 1.5  | 2/3·Um  | 100 | periodic |
| 3D-1Z | 3   | 2.5 × 0.41 × 0.41| (0.50, 0.20), axis ∥ z | 0.45 | 4/9·Um | 20  | steady   |
| 3D-2Z | 3   | 2.5 × 0.41 × 0.41| (0.50, 0.20), axis ∥ z | 2.25 | 4/9·Um | 100 | periodic |

Inflow (parabolic): 2D U(y) = 4·Um·y(H−y)/H²; 3D U(y,z) = 16·Um·yz(H−y)(H−z)/H⁴.
Re = Ū·D/ν. No-slip on channel walls and cylinder; velocity inlet; pressure outlet.

Quantities: F_D, F_L on the cylinder → cD = 2F_D/(ρŪ²D) (2D) or 2F_D/(ρŪ²DH) (3D),
same for cL; ΔP = p(front) − p(back) with front/back = cylinder-surface points at
(0.15,0.20)/(0.25,0.20) (2D) and (0.45,0.20,0.205)/(0.55,0.20,0.205) (3D);
St = f·D/Ū from the cL oscillation frequency (unsteady cases only).

Reference intervals (1996 paper / FeatFlow): 2D-1 cD∈[5.57,5.59], cL∈[0.0104,0.0110],
ΔP∈[0.1172,0.1176]; 2D-2 cDmax∈[3.22,3.24], cLmax∈[0.99,1.01], St∈[0.295,0.305],
ΔP(t0+T/2)∈[2.46,2.50]; 3D-1Z cD∈[6.05,6.25], cL∈[0.008,0.010], ΔP∈[0.165,0.175];
3D-2Z cDmax∈[3.20,3.30], St∈[0.26,0.30] (approximate; other 3D-2Z values not
reliably sourced — stored as None). At the coarse resolutions feasible on a laptop
CPU with simple BCs, expect a few-% agreement for the steady cases, not
benchmark-grade accuracy; the point is correct machinery + reconstructable data.

# Design

## New package `stbench/` (kept separate from the task01 `lbm/` package)

```
stbench/
  lattice.py     # D2Q9 / D3Q19: velocities c, weights w, opposite dirs, feq()
  units.py       # lattice <-> physical unit conversion (dx, dt, rho scaling)
  cases.py       # case definitions, geometry masks, inflow profiles, reference data
  solver.py      # numpy solver: BGK collide + roll-streaming + halfway bounce-back
                 #   + non-equilibrium-extrapolation inlet/outlet, inflow ramp-up
  quantities.py  # momentum-exchange force -> cD/cL, ΔP probes, Strouhal from cL series
  export.py      # npz + json-metadata writer for time series and field snapshots
  solver_xlb.py  # XLB backend producing the same data schema
generate_st_data.py          # CLI: --backend {python,xlb} --case {2D-1,2D-2,3D-1Z,3D-2Z}
reconstruct_st_quantities.py # CLI: recompute cD/cL/ΔP/St from exported data, compare
```

Rationale (follows the repo's notebook-to-headless skill conventions):
- physics (lattice, units, geometry, quantities, export schema) is shared by both
  backends — single source of truth; only `solver.py` / `solver_xlb.py` differ.
- dimension-generic code: arrays shaped (*grid, Q); the same solver runs 2D and 3D
  by swapping the lattice and masks. No separate 3D code path to keep in sync.
- thin argparse CLIs, heavy imports after argparse, Agg matplotlib, outputs in
  `output/`, defaults reproduce the benchmark cases at a CPU-feasible resolution.

## Numerical choices (educational-simple, correctness-verifiable)

- BGK collision; τ from ν via τ = 3ν_lat + 0.5. dt chosen from a target lattice
  inflow velocity u_lat(Um) (default 0.07) → dt = u_lat·dx/Um; resolution parameter
  N = lattice nodes per diameter D → dx = D/N.
- Walls/cylinder: halfway bounce-back on precomputed boundary links (staircase
  cylinder). Channel walls are one solid node layer; effective wall sits half a
  cell inside → dx = H/(ny−2).
- Inlet/outlet: Guo non-equilibrium extrapolation (f = feq(target) + fneq(neighbor));
  inlet target = parabolic profile (ρ from neighbor), outlet target ρ = 1
  (u from neighbor). Inflow ramped smoothly over configurable startup time.
- Forces: momentum-exchange method over cylinder boundary links,
  F = Σ 2 f_i^post-collision(x_fluid) c_i — the same formula the reconstruction
  script applies to exported f snapshots.
- ΔP from ρ at nearest fluid nodes to the probe points; p = cs²(ρ−ρ_ref)·(dx/dt)².
- St from the dominant FFT peak of the cL(t) tail (post-transient window).
- Coefficients computed fully in lattice units (dimensionless — no conversion);
  ΔP and time converted via `units.py`.

## Data schema (per run: one `<name>.npz` + `<name>.json`)

- json: full case definition, dx, dt, τ, u_lat, grid shape, probe indices, backend,
  git commit, conversion factors — everything needed for reconstruction.
- npz: `t_series` (step, t_phys, cD, cL, ΔP each sample), `rho`/`u` snapshots
  (nsnap, *grid[, dim]) float32, `f` snapshots (post-collision, float32, own
  interval), `obstacle_mask`, `solid_mask`, snapshot step indices, and the derived
  scalars (cD/cL/ΔP steady or max, St) as attributes in the json.

## XLB backend

`pip install xlb`; JAX CPU backend (no GPU here). Map the same case spec to XLB:
grid_factory, IncompressibleNavierStokesStepper (BGK), RegularizedBC/EquilibriumBC
velocity inlet with parabolic profile, ExtrapolationOutflowBC/pressure outlet,
HalfwayBounceBackBC walls+cylinder, MomentumTransfer for forces, Macroscopic for
rho/u export. API details to be confirmed against the installed version — adapt,
and if a piece is missing (e.g. non-uniform inlet profile), document the fallback.

# Steps (one commit each, verified before committing)

1. This plan.
2. Add `xlb` dependency, `uv sync`, verify import + inspect available API.
3. `stbench/lattice.py` — verify: weights sum to 1, moment conditions Σwᵢcᵢcᵢ=cs²I,
   opposite-direction table, feq zero-velocity limit.
4. `stbench/units.py` — verify round-trips and Re invariance under unit maps.
5. `stbench/cases.py` — verify geometry (mask areas vs πr², probe placement,
   profile mean = Ū to discretization error, Re numbers).
6. `stbench/solver.py` — verify on an empty channel: converges to Poiseuille
   parabola (2D) against the analytic profile; mass conservation.
7. `stbench/quantities.py` — verify: 2D-1 at N=20 gives cD/cL/ΔP within ~5% of the
   reference intervals; Strouhal extraction on a synthetic sine.
8. `stbench/export.py` + `generate_st_data.py` (python backend) — run small 2D-1,
   check schema completeness.
9. 3D (python): coarse 3D-1Z run — stability, mass conservation, cD in the right
   ballpark; document expected coarse-grid error.
10. `stbench/solver_xlb.py` + CLI wiring — same schema; compare cD/cL/ΔP against
    the python backend on 2D-1 (should agree within a few %).
11. `reconstruct_st_quantities.py` — recompute cD/cL from f snapshots, ΔP from ρ,
    St from cL series; assert match with exported time series (float32 tolerance).
12. README section documenting the four generation combinations + full-size-run
    guidance for the remote server.
