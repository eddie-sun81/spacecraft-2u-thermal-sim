"""A/B hardware trade study + 200-sample Monte Carlo + tornado sensitivity -> results/."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from thermal_network import (T_SUN, PERIOD, env_loads, Config, with_, solve_orbits, cyclic_metrics, orbit_avg_flows,
                             k2c, last_orbit_mask)

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
T_MAX_C, T_MIN_C = 65.0, -10.0
SEED = 20260101
N_MC = 200

# Coating properties (assumed representative of white paint, BOL -> EOL)
EPS_BOL, EPS_EOL = 0.88, 0.84
ALPHA_BOL, ALPHA_EOL = 0.20, 0.32
HC_DRY, HC_TIM = 1500.0, 8000.0   # W/m^2/K
K_AL, K_HP = 167.0, 2500.0        # W/m/K (HP = effective copper-water envelope k)

BASE = Config(name="1 Baseline")
CFG2 = with_(BASE, name="2 High-eps coating", eps_rad=EPS_BOL, alpha_rad=ALPHA_BOL)
CFG3 = with_(BASE, name="3 TIM + torqued joint", h_c=HC_TIM)
CFG4 = with_(BASE, name="4 Full flight", eps_rad=EPS_BOL, alpha_rad=ALPHA_BOL, h_c=HC_TIM, k_bus=K_HP)
CONFIGS = [BASE, CFG2, CFG3, CFG4]


def margins(m):
    return dict(hot_margin_C=T_MAX_C - m["peak_junction_C"], cold_margin_C=m["min_junction_C"] - T_MIN_C)


def run_trade():
    rows, series = [], {}
    for cfg in CONFIGS:
        res = solve_orbits(cfg)
        m = cyclic_metrics(res)
        rows.append(dict(config=cfg.name, h_c=cfg.h_c, k_bus=cfg.k_bus, eps_rad=cfg.eps_rad,
                         alpha_rad=cfg.alpha_rad, **m, **margins(m)))
        series[cfg.name] = res
    df = pd.DataFrame(rows)
    b = df.loc[0, "peak_junction_C"]
    df["peak_reduction_vs_baseline_K"] = b - df["peak_junction_C"]
    df["peak_reduction_vs_baseline_pct"] = 100 * (b - df["peak_junction_C"]) / b  # on deg C scale
    return df, series


def mc_cfg(u_deg, hc, p_scale):
    """Flight config with BOL->EOL degradation fraction u_deg in [0,1]."""
    return with_(CFG4, h_c=hc,
                 eps_rad=EPS_BOL + u_deg * (EPS_EOL - EPS_BOL),
                 alpha_rad=ALPHA_BOL + u_deg * (ALPHA_EOL - ALPHA_BOL)), p_scale


def run_mc(n=N_MC):
    rng = np.random.default_rng(SEED)
    # h_c: lognormal about 8000, 25% sigma, clipped to [4000, 14000] (preload relaxation to torque variation)
    hc = np.clip(HC_TIM * np.exp(rng.normal(0, 0.25, n)), 4000, 14000)
    u = rng.uniform(0, 1, n)            # BOL (0) -> EOL (1) coating degradation
    ps = rng.uniform(0.9, 1.1, n)       # +/-10 % power
    rows = []
    for i in range(n):
        cfg, p = mc_cfg(u[i], hc[i], ps[i])
        m = cyclic_metrics(solve_orbits(cfg, power_scale=p))
        rows.append(dict(run=i, h_c=hc[i], degradation=u[i], eps=cfg.eps_rad, alpha=cfg.alpha_rad,
                         power_scale=p, peak_junction_C=m["peak_junction_C"], min_junction_C=m["min_junction_C"]))
    return pd.DataFrame(rows)


def run_tornado():
    """One-at-a-time swing of peak junction T about the nominal (BOL, 25 W) flight config."""
    def peak(cfg, p=1.0):
        return cyclic_metrics(solve_orbits(cfg, power_scale=p))["peak_junction_C"]
    nom = peak(CFG4)
    sweeps = {
        "Contact conductance h_c (4000-14000 W/m²·K)": (peak(with_(CFG4, h_c=4000)), peak(with_(CFG4, h_c=14000))),
        "Emissivity eps (0.84-0.88)": (peak(with_(CFG4, eps_rad=EPS_EOL)), peak(CFG4)),
        "Absorptivity alpha (0.20-0.32)": (peak(with_(CFG4, alpha_rad=ALPHA_EOL)), peak(CFG4)),
        "Peak power (+/-10 %)": (peak(CFG4, 1.1), peak(CFG4, 0.9)),
    }
    rows = []
    for k, (hot, cold) in sweeps.items():
        rows.append(dict(parameter=k, T_high_case_C=hot, T_low_case_C=cold, nominal_C=nom, swing_K=abs(hot - cold)))
    return pd.DataFrame(rows).sort_values("swing_K", ascending=False).reset_index(drop=True)


def main():
    RES.mkdir(exist_ok=True)
    trade, series = run_trade()
    trade.to_csv(RES / "trade_study.csv", index=False)

    # time series for plots (final orbit and full run) -> csv
    for name in (BASE.name, CFG4.name):
        r = series[name]
        cols = {"t_s": r["t"]}
        from thermal_network import NODE_NAMES
        for i, nn in enumerate(NODE_NAMES):
            cols[f"T{i+1}_{nn}_C"] = k2c(r["T"][:, i])
        df_ts = pd.DataFrame(cols)
        keep = (np.arange(len(df_ts)) % 6 == 0) | (np.isclose(df_ts.t_s % PERIOD, 0)) | (np.arange(len(df_ts)) == len(df_ts) - 1)
        df_ts[keep].to_csv(RES / f"timeseries_{name.split()[1].lower()}.csv", index=False)

    flows = orbit_avg_flows(series[CFG4.name])
    mc = run_mc()
    mc.to_csv(RES / "monte_carlo_runs.csv", index=False)
    tor = run_tornado()
    tor.to_csv(RES / "tornado.csv", index=False)

    fs = T_SUN / PERIOD
    ew_s, er_s = env_loads(CFG4, True); ew_e, er_e = env_loads(CFG4, False)
    env_w, env_r = fs * ew_s + (1 - fs) * ew_e, fs * er_s + (1 - fs) * er_e
    p_fpga = fs * CFG4.p_peak + (1 - fs) * CFG4.p_standby
    balance = dict(fpga_avg_W=p_fpga, battery_W=CFG4.p_batt, env_wall_W=env_w, env_radiator_W=env_r,
                   total_in_W=p_fpga + CFG4.p_batt + env_w + env_r,
                   total_radiated_W=flows["rad_wall"] + flows["rad_radiator"])
    hot95 = float(np.percentile(mc.peak_junction_C, 95))
    cold95 = float(np.percentile(mc.min_junction_C, 5))   # worst-case cold = 5th pct of minimum temperature
    flight = trade[trade.config == CFG4.name].iloc[0]
    summary = dict(
        requirements=dict(T_max_C=T_MAX_C, T_min_C=T_MIN_C),
        assumptions=dict(eps_bol=EPS_BOL, eps_eol=EPS_EOL, alpha_bol=ALPHA_BOL, alpha_eol=ALPHA_EOL,
                         h_c_dry=HC_DRY, h_c_tim=HC_TIM, k_al=K_AL, k_heatpipe_eff=K_HP,
                         A_rad_m2=BASE.A_rad, A_wall_m2=BASE.A_wall, n_orbits=5, n_mc=N_MC, mc_seed=SEED),
        configs={r.config: {k: (float(v) if not isinstance(v, str) else v) for k, v in r._asdict().items() if k != "Index"}
                 for r in trade.itertuples()},
        monte_carlo=dict(
            n=int(len(mc)), hot_mean_C=float(mc.peak_junction_C.mean()),
            hot_p95_C=hot95, hot_max_C=float(mc.peak_junction_C.max()),
            cold_p05_C=cold95, cold_min_C=float(mc.min_junction_C.min()),
            hot_p95_margin_C=T_MAX_C - hot95, cold_p05_margin_C=cold95 - T_MIN_C,
            frac_runs_over_65C_pct=float(100 * (mc.peak_junction_C > T_MAX_C).mean()),
            frac_runs_under_m10C_pct=float(100 * (mc.min_junction_C < T_MIN_C).mean())),
        tornado=tor.to_dict(orient="records"),
        flight_flows_W=flows,
        flight_energy_balance_W=balance,
        flight_node_orbit_extremes_C={
            nn: [float(k2c(series[CFG4.name]["T"][last_orbit_mask(series[CFG4.name]), i]).min()),
                 float(k2c(series[CFG4.name]["T"][last_orbit_mask(series[CFG4.name]), i]).max())]
            for i, nn in enumerate(__import__("thermal_network").NODE_NAMES)},
        max_energy_residual_rel=float(trade.energy_residual_rel.max()),
        max_convergence_dpeak_K=float(trade.convergence_dpeak_K.max()),
    )
    (RES / "summary_metrics.json").write_text(json.dumps(summary, indent=2))
    print(trade[["config", "peak_junction_C", "min_junction_C", "hot_margin_C", "cold_margin_C"]].round(2).to_string())
    print(json.dumps(summary["monte_carlo"], indent=1)); print(tor.round(2).to_string())


if __name__ == "__main__":
    main()
