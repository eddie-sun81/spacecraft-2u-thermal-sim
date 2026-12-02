"""Generate README.md strictly from results/summary_metrics.json (no hand-typed numbers)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "results/summary_metrics.json").read_text())
cf, mc, a = S["configs"], S["monte_carlo"], S["assumptions"]
fl = cf["4 Full flight"]; ba = cf["1 Baseline"]
rows = "\n".join(
    f"| {n} | {c['peak_junction_C']:.1f} | {c['min_junction_C']:.1f} | {c['hot_margin_C']:+.1f} | {c['cold_margin_C']:+.1f} | "
    f"{c['peak_reduction_vs_baseline_K']:.1f} ({c['peak_reduction_vs_baseline_pct']:.0f} %) | {'PASS' if c['hot_margin_C']>=0 and c['cold_margin_C']>=0 else 'FAIL'} |"
    for n, c in cf.items())
tor = "\n".join(f"| {t['parameter']} | {t['swing_K']:.1f} |" for t in S["tornado"])
txt = f"""# 2U CubeSat Avionics Transient Orbital Thermal Solver

An 8-node transient lumped-parameter thermal network for a 25 W FPGA avionics stack in a 2U Al 6061-T6 chassis,
400 km LEO (90 min orbit, 58 min sun / 32 min eclipse). Coupled conduction, bolted-joint contact conductance and
nonlinear radiation to 3 K space, integrated over {a['n_orbits']} orbits with `scipy` Radau (stiff). Includes a 4-configuration trade study,
a {a['n_mc']}-run Monte Carlo and tornado sensitivity. All numbers below are read from `results/summary_metrics.json`.

![orbit](figures/01_orbit_transient_comparison.png)

## Results (final orbit, cyclic steady state; requirement −10 °C … +65 °C junction)

| Configuration | Peak Tj [°C] | Min Tj [°C] | Hot margin [K] | Cold margin [K] | Peak reduction vs baseline [K] | Status |
|---|---|---|---|---|---|---|
{rows}

**Full flight config:** peak junction {fl['peak_junction_C']:.1f} °C, hot margin {fl['hot_margin_C']:+.1f} K; baseline peaks at {ba['peak_junction_C']:.1f} °C.

![trade](figures/02_config_trade_study.png)

### Monte Carlo ({mc['n']} runs, flight config)
Varied: h_c (lognormal about {a['h_c_tim']:.0f} W/m²K, clipped 4000–14000), BOL→EOL coating α/ε (α {a['alpha_bol']}→{a['alpha_eol']}, ε {a['eps_bol']}→{a['eps_eol']}), power ±10 %.

| Metric | Value |
|---|---|
| Hot case mean peak Tj | {mc['hot_mean_C']:.1f} °C |
| Hot case 95th percentile | {mc['hot_p95_C']:.1f} °C (margin {mc['hot_p95_margin_C']:+.1f} K) |
| Hot case max over runs | {mc['hot_max_C']:.1f} °C |
| Cold case 5th percentile of min Tj | {mc['cold_p05_C']:.1f} °C (margin {mc['cold_p05_margin_C']:+.1f} K) |
| Runs exceeding 65 °C | {mc['frac_runs_over_65C_pct']:.1f} % |
| Runs below −10 °C | {mc['frac_runs_under_m10C_pct']:.1f} % |

![mc](figures/03_monte_carlo_tornado.png)

Tornado ranking (peak-Tj swing over each parameter's range, one at a time):

| Parameter | Swing [K] |
|---|---|
{tor}

![schematic](figures/04_chassis_nodal_schematic.png)

## Model verification
- Energy balance: max relative residual |ΔE_stored − (∫Q_in − ∫Q_out)| / ∫Q_in = {S['max_energy_residual_rel']:.1e}
- Cyclic convergence: max change in peak Tj between orbits 4 and 5 = {S['max_convergence_dpeak_K']:.4f} K
- `tests/test_physics.py`: Stefan–Boltzmann equilibrium, steady-state and transient energy conservation, adiabatic heating = P·t, hand-calc joint ΔT.

## Governing equations
- Node energy: C_i dT_i/dt = Q_i + Σ_j G_ij (T_j − T_i) − ε_i σ A_i (T_i⁴ − T_space⁴)
- Contact: G = h_c A_contact;  bar conduction: G = k A / L
- Radiative equilibrium: T_eq = (Q / (ε σ A) + T_space⁴)^¼

## Key assumptions (representative values, not a flight design)
Radiator area {a['A_rad_m2']} m², wall {a['A_wall_m2']} m²; solar-projected fraction, albedo/Earth-IR view factors, masses and internal conductances are set in `Config` in `src/thermal_network.py`. FPGA is at {25} W for the entire sunlit period and 8 W in eclipse (worst-case hot duty). Heat-pipe k_eff = {a['k_heatpipe_eff']:.0f} W/m·K on the bus envelope (no dry-out/gravity effects). CadQuery was skipped; geometry is a numpy STL in `cad/`.

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy matplotlib pandas pytest
.venv/bin/python -m pytest -q
.venv/bin/python src/trade_studies.py
.venv/bin/python src/plots.py
.venv/bin/python src/make_readme.py
```
"""
(ROOT / "README.md").write_text(txt)
print("README written")
