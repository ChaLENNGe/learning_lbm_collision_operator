"""V3 — physics validation vs Schäfer-Turek references (docs/VV_DESIGN.md).

Opt-in (`pytest -m validation`): tens of minutes, failures need physical
interpretation. Tolerance bands scale with resolution because the staircase
cylinder bias is ~1/N (measured +7% cD at N=20); the Strouhal number is the
primary coarse-grid signal (inside the published interval already at N=15).
"""
import subprocess
import sys

import numpy as np
import pytest

from stbench.cases import CASES
from stbench.quantities import coefficients, pressure_difference, strouhal
from stbench.solver import Solver

pytestmark = pytest.mark.validation


def test_2d1_reference_quantities_n20():
    """Steady Re=20 case at N=20 within resolution-scaled bands of the 1996
    reference intervals (cD 5.57-5.59, dP 0.1172-0.1176, cL 0.0104-0.0110)."""
    case = CASES["2D-1"]
    s = Solver(case, 20)
    cd_tail = []
    for step in range(30000):
        force = s.step()
        if step >= 27000 and step % 20 == 0:
            cd_tail.append(coefficients(force, case, s.units))
    rho, _ = s.macroscopic()
    dP = pressure_difference(rho, s.geo, s.units)
    cD = float(np.mean([c[0] for c in cd_tail]))
    cL = float(np.mean([c[1] for c in cd_tail]))

    cd_ref = np.mean(case.reference["cD"])
    dp_ref = np.mean(case.reference["dP"])
    assert abs(cD / cd_ref - 1) < 0.10, f"cD={cD:.4f} vs ref {cd_ref:.4f}"
    assert abs(dP / dp_ref - 1) < 0.06, f"dP={dP:.5f} vs ref {dp_ref:.5f}"
    assert 0.0 < cL < 0.05, f"cL={cL:.5f}"


def test_2d2_strouhal_n15():
    """Unsteady Re=100 case: St in a band around the reference interval
    [0.295, 0.305]; requires developed vortex shedding."""
    case = CASES["2D-2"]
    s = Solver(case, 15, u_lat=0.1)
    n_steps = int(round(8.0 / s.units.dt))
    cl, times = [], []
    for step in range(n_steps):
        force = s.step()
        if step % 10 == 0:
            cl.append(coefficients(force, case, s.units)[1])
            times.append(step * s.units.dt)
    St, f = strouhal(np.array(cl), times[1] - times[0], case)
    assert 0.28 < St < 0.32, f"St={St:.4f}"


def test_cross_backend_consistency():
    """Two independent implementations sharing only the geometry definition
    must agree on tail-averaged quantities: the strongest available
    correctness evidence absent an analytic solution."""
    out = {}
    for backend in ("python", "xlb"):
        r = subprocess.run(
            [sys.executable, "generate_st_data.py", "--backend", backend,
             "--case", "2D-1", "--resolution", "10", "--t-end", "20",
             "--series-every", "20", "--fields-every", "100000",
             "--f-every", "100000", "--output-dir", "output",
             "--name", f"vv_xback_{backend}"],
            capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        d = np.load(f"output/vv_xback_{backend}.npz")
        n = len(d["cD_series"])
        out[backend] = (d["cD_series"][3 * n // 4:].mean(),
                        d["dP_series"][3 * n // 4:].mean())
    cd_py, dp_py = out["python"]
    cd_x, dp_x = out["xlb"]
    assert abs(cd_py / cd_x - 1) < 0.10, (cd_py, cd_x)
    assert abs(dp_py / dp_x - 1) < 0.10, (dp_py, dp_x)


def test_data_self_containedness(tmp_path):
    """The training-data product contract: cD/cL/dP/St must be reconstructable
    from the exported arrays + metadata alone."""
    r = subprocess.run(
        [sys.executable, "generate_st_data.py", "--case", "2D-1",
         "--resolution", "8", "--t-end", "1.5", "--series-every", "20",
         "--fields-every", "200", "--f-every", "200",
         "--output-dir", str(tmp_path), "--name", "vv_recon"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run(
        [sys.executable, "reconstruct_st_quantities.py",
         str(tmp_path / "vv_recon.npz")],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-500:]
    assert "RECONSTRUCTION OK" in r.stdout
