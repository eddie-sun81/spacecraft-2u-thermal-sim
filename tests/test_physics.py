import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from thermal_network import (Config, SIGMA, T_SPACE, with_, steady_state, solve_orbits,
                             cyclic_metrics, source_vector, rad_out, PERIOD, N)


def test_stefan_boltzmann_equilibrium_isothermal_limit():
    """Huge conductances + only radiator radiating => eps*sigma*A*(T^4-Ts^4) = P_total."""
    cfg = with_(Config(), G12=1e4, G13=1e4, G23=1e4, G34=1e4, G67=1e4, G68=1e4,
                h_c=1e7, k_bus=1e7, A_wall=1e-12, alpha_rad=0.0, F_earth=0.0, p_batt=0.0,
                eps_rad=0.85, A_rad=0.05)
    T = steady_state(cfg, sunlit=True)
    P = cfg.p_peak
    T_analytic = (P / (cfg.eps_rad * SIGMA * cfg.A_rad) + T_SPACE ** 4) ** 0.25
    assert np.allclose(T, T_analytic, rtol=1e-4)


def test_steady_state_energy_balance_full_network():
    cfg = with_(Config(), eps_rad=0.88, alpha_rad=0.2, h_c=8000, k_bus=2500)
    for sunlit in (True, False):
        T = steady_state(cfg, sunlit)
        q_in = source_vector(cfg, sunlit).sum()
        assert sum(rad_out(cfg, T)) == pytest.approx(q_in, rel=1e-8)


def test_transient_energy_conservation():
    res = solve_orbits(with_(Config(), eps_rad=0.88, alpha_rad=0.2, h_c=8000, k_bus=2500))
    assert res["energy_residual_rel"] < 1e-6


def test_no_loss_adiabatic_heating_is_exactly_P_t():
    """Disable radiation & environment: stored energy must rise by P*t (conduction conserves energy)."""
    cfg = with_(Config(), eps_rad=0.0, eps_wall=0.0, alpha_rad=0.0, alpha_wall=0.0,
                F_earth=0.0, p_batt=0.0, p_standby=25.0)
    res = solve_orbits(cfg, n_orbits=1)
    dE = res["stored"][-1] - res["stored"][0]
    assert dE == pytest.approx(25.0 * PERIOD, rel=1e-6)


def test_series_conduction_hand_calc():
    """Steady 1-D chain with fixed through-flow: dT across the joint = Q/(h_c A)."""
    cfg = Config()
    Q = 10.0
    assert Q / cfg.G45 == pytest.approx(10.0 / (1500.0 * 1.2e-3))


def test_cyclic_steady_state_converged_and_monotone_trades():
    base = Config()
    coat = with_(base, eps_rad=0.88, alpha_rad=0.2)
    mb = cyclic_metrics(solve_orbits(base)); mc = cyclic_metrics(solve_orbits(coat))
    assert mb["convergence_dpeak_K"] < 0.1 and mc["convergence_dpeak_K"] < 0.1
    assert mc["peak_junction_C"] < mb["peak_junction_C"]
