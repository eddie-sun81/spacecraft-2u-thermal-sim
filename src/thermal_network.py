"""8-node transient lumped-parameter thermal network for a 2U CubeSat avionics chassis.

Nodes (0-indexed internally, 1-indexed in the docs):
 1 FPGA junction   2 PCB   3 Thermal spreader   4 Bolted TIM interface
 5 Heat-pipe / conduction bus   6 Chassis wall   7 External radiator plate   8 Battery bay

All temperatures in kelvin inside the solver; helpers convert to deg C.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.integrate import solve_ivp

SIGMA = 5.670374419e-8  # W/m^2/K^4
S_SOLAR = 1361.0        # W/m^2
Q_EARTH_IR = 237.0      # W/m^2
ALBEDO = 0.30
T_SPACE = 3.0           # K
PERIOD = 90 * 60.0      # s
T_SUN = 58 * 60.0       # s sunlit
T_ECL = PERIOD - T_SUN  # s eclipse (32 min)

NODE_NAMES = ["FPGA Junction", "PCB", "Thermal Spreader", "Bolted TIM Interface",
              "Heat-Pipe / Cond. Bus", "Chassis Wall", "Radiator Plate", "Battery Bay"]
N = 8


@dataclass(frozen=True)
class Config:
    name: str = "Baseline"
    # --- conduction / contact ---
    h_c: float = 1500.0        # bolted joint contact conductance [W/m^2/K] (dry Al-Al)
    A_contact: float = 1.2e-3  # joint contact area [m^2]
    k_bus: float = 167.0       # conduction-bus effective conductivity [W/m/K] (Al 6061-T6)
    A_bus: float = 1.2e-3      # bus cross-section [m^2]
    L_bus: float = 0.08        # bus length [m]
    G12: float = 0.8           # junction -> PCB (solder balls) [W/K]
    G13: float = 3.0           # junction -> spreader (lid, 1/Rjc) [W/K]
    G23: float = 1.0           # PCB -> spreader (standoffs) [W/K]
    G34: float = 8.0           # spreader -> TIM interface plate [W/K]
    G67: float = 10.0          # chassis wall -> radiator plate [W/K]
    G68: float = 0.6           # chassis wall -> battery bay [W/K]
    # --- thermal mass [J/K] ---
    C: tuple = (15.0, 120.0, 60.0, 8.0, 90.0, 314.0, 135.0, 200.0)
    # --- optical / geometry ---
    eps_rad: float = 0.20      # radiator IR emissivity
    alpha_rad: float = 0.30    # radiator solar absorptivity
    eps_wall: float = 0.80     # chassis wall (clear anodize)
    alpha_wall: float = 0.50
    A_rad: float = 0.07        # [m^2]
    A_wall: float = 0.04       # [m^2]
    f_sun: float = 0.35        # mean solar-projected area fraction
    F_alb: float = 0.20        # albedo view factor (sunlit only)
    F_earth: float = 0.30      # Earth-IR view factor
    # --- power [W] ---
    p_peak: float = 25.0
    p_standby: float = 8.0
    p_batt: float = 1.0

    @property
    def G45(self):
        return self.h_c * self.A_contact

    @property
    def G56(self):
        return self.k_bus * self.A_bus / self.L_bus

    def links(self):
        return [(0, 1, self.G12), (0, 2, self.G13), (1, 2, self.G23), (2, 3, self.G34),
                (3, 4, self.G45), (4, 5, self.G56), (5, 6, self.G67), (5, 7, self.G68)]


def c2k(c): return np.asarray(c) + 273.15
def k2c(k): return np.asarray(k) - 273.15


def fpga_power(cfg: Config, sunlit: bool) -> float:
    return cfg.p_peak if sunlit else cfg.p_standby


def env_loads(cfg: Config, sunlit: bool):
    """Absorbed environmental heat [W] on (wall, radiator)."""
    def q(alpha, eps, A):
        solar = alpha * A * (S_SOLAR * cfg.f_sun + ALBEDO * S_SOLAR * cfg.F_alb) if sunlit else 0.0
        ir = eps * A * Q_EARTH_IR * cfg.F_earth
        return solar + ir
    return q(cfg.alpha_wall, cfg.eps_wall, cfg.A_wall), q(cfg.alpha_rad, cfg.eps_rad, cfg.A_rad)


def rad_out(cfg: Config, T):
    """Radiated heat [W] from (wall node 6, radiator node 7)."""
    return (cfg.eps_wall * SIGMA * cfg.A_wall * (T[5] ** 4 - T_SPACE ** 4),
            cfg.eps_rad * SIGMA * cfg.A_rad * (T[6] ** 4 - T_SPACE ** 4))


def source_vector(cfg: Config, sunlit: bool, power_scale: float = 1.0):
    q = np.zeros(N)
    q[0] = fpga_power(cfg, sunlit) * power_scale
    q[7] = cfg.p_batt
    qw, qr = env_loads(cfg, sunlit)
    q[5] += qw
    q[6] += qr
    return q


def _deriv(cfg: Config, T, q_src):
    """dT/dt (K/s), plus instantaneous total input & radiated power."""
    flux = np.zeros(N)
    for i, j, G in cfg.links():
        f = G * (T[i] - T[j])
        flux[i] -= f
        flux[j] += f
    rw, rr = rad_out(cfg, T)
    flux[5] -= rw
    flux[6] -= rr
    C = np.asarray(cfg.C)
    return (flux + q_src) / C, q_src.sum(), rw + rr


def steady_state(cfg: Config, sunlit=True, power_scale=1.0, T0=300.0):
    """Steady state for constant loads (used for tests and schematics)."""
    from scipy.optimize import fsolve
    q = source_vector(cfg, sunlit, power_scale)
    f = lambda T: _deriv(cfg, T, q)[0] * np.asarray(cfg.C)
    return fsolve(f, np.full(N, T0), xtol=1e-12)


def solve_orbits(cfg: Config, n_orbits: int = 5, power_scale: float = 1.0,
                 T_init: float = 290.0, dt_out: float = 5.0):
    """Integrate n_orbits with Radau; the power/env step is handled by splitting at phase boundaries."""
    y = np.concatenate([np.full(N, T_init), [0.0, 0.0]])  # + cumulative E_in, E_out [J]
    C = np.asarray(cfg.C)
    ts, Ts, Ein, Eout = [], [], [], []
    for k in range(n_orbits):
        for sunlit, dur in ((True, T_SUN), (False, T_ECL)):
            q = source_vector(cfg, sunlit, power_scale)
            def rhs(t, y, q=q):
                dT, qin, qout = _deriv(cfg, y[:N], q)
                return np.concatenate([dT, [qin, qout]])
            t0 = k * PERIOD + (0.0 if sunlit else T_SUN)
            te = np.arange(0.0, dur + 1e-9, dt_out) + t0
            te[-1] = t0 + dur
            sol = solve_ivp(rhs, (t0, t0 + dur), y, method="Radau", t_eval=te,
                            rtol=1e-8, atol=np.array([1e-7] * N + [1e-3, 1e-3]))
            if not sol.success:
                raise RuntimeError(sol.message)
            ts.append(sol.t); Ts.append(sol.y[:N].T)
            Ein.append(sol.y[N]); Eout.append(sol.y[N + 1])
            y = sol.y[:, -1].copy()
    t = np.concatenate(ts); T = np.vstack(Ts)
    E_in = np.concatenate(Ein); E_out = np.concatenate(Eout)
    stored = T @ C
    resid = (stored[-1] - stored[0]) - (E_in[-1] - E_out[-1])
    scale = max(abs(E_in[-1]), 1.0)
    return dict(cfg=cfg, t=t, T=T, E_in=E_in, E_out=E_out, stored=stored,
                energy_residual_J=float(resid), energy_residual_rel=float(abs(resid) / scale))


def last_orbit_mask(res):
    n = round(res["t"][-1] / PERIOD)
    return res["t"] >= (n - 1) * PERIOD


def cyclic_metrics(res) -> dict:
    """Peak/min junction temperature in the final orbit [deg C] + convergence vs the previous orbit."""
    t, T = res["t"], res["T"]
    n = round(t[-1] / PERIOD)
    m5 = t >= (n - 1) * PERIOD
    m4 = (t >= (n - 2) * PERIOD) & (t < (n - 1) * PERIOD)
    j5, j4 = k2c(T[m5, 0]), k2c(T[m4, 0])
    return dict(
        peak_junction_C=float(j5.max()), min_junction_C=float(j5.min()),
        peak_radiator_C=float(k2c(T[m5, 6]).max()), min_radiator_C=float(k2c(T[m5, 6]).min()),
        peak_battery_C=float(k2c(T[m5, 7]).max()), min_battery_C=float(k2c(T[m5, 7]).min()),
        convergence_dpeak_K=float(abs(j5.max() - j4.max())),
        energy_residual_rel=res["energy_residual_rel"],
    )


def orbit_avg_flows(res) -> dict:
    """Time-averaged link heat flows [W] over the final orbit (cyclic steady state)."""
    cfg, t, T = res["cfg"], res["t"], res["T"]
    m = last_orbit_mask(res)
    tt, TT = t[m], T[m]
    out = {}
    for i, j, G in cfg.links():
        out[f"{i+1}->{j+1}"] = float(np.trapezoid(G * (TT[:, i] - TT[:, j]), tt) / (tt[-1] - tt[0]))
    rw = np.array([rad_out(cfg, x) for x in TT])
    out["rad_wall"] = float(np.trapezoid(rw[:, 0], tt) / (tt[-1] - tt[0]))
    out["rad_radiator"] = float(np.trapezoid(rw[:, 1], tt) / (tt[-1] - tt[0]))
    return out


def with_(cfg: Config, **kw) -> Config:
    return replace(cfg, **kw)
