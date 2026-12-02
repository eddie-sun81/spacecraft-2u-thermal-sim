# 2U CubeSat Avionics Transient Orbital Thermal Solver

An 8-node transient lumped-parameter thermal network for a 25 W FPGA avionics stack in a 2U Al 6061-T6 chassis,
400 km LEO (90 min orbit, 58 min sun / 32 min eclipse). Coupled conduction, bolted-joint contact conductance and
nonlinear radiation to 3 K space, integrated over 5 orbits with `scipy` Radau (stiff). Includes a 4-configuration trade study,
a 200-run Monte Carlo and tornado sensitivity. All numbers below are read from `results/summary_metrics.json`.

![orbit](figures/01_orbit_transient_comparison.png)

## Results (final orbit, cyclic steady state; requirement −10 °C … +65 °C junction)

| Configuration | Peak Tj [°C] | Min Tj [°C] | Hot margin [K] | Cold margin [K] | Peak reduction vs baseline [K] | Status |
|---|---|---|---|---|---|---|
| 1 Baseline | 126.1 | 63.8 | -61.1 | +73.8 | 0.0 (0 %) | FAIL |
| 2 High-eps coating | 69.5 | 12.4 | -4.5 | +22.4 | 56.6 (45 %) | FAIL |
| 3 TIM + torqued joint | 115.6 | 57.9 | -50.6 | +67.9 | 10.5 (8 %) | FAIL |
| 4 Full flight | 50.3 | 1.7 | +14.7 | +11.7 | 75.8 (60 %) | PASS |

**Full flight config:** peak junction 50.3 °C, hot margin +14.7 K; baseline peaks at 126.1 °C.

![trade](figures/02_config_trade_study.png)

### Monte Carlo (200 runs, flight config)
Varied: h_c (lognormal about 8000 W/m²K, clipped 4000–14000), BOL→EOL coating α/ε (α 0.2→0.32, ε 0.88→0.84), power ±10 %.

| Metric | Value |
|---|---|
| Hot case mean peak Tj | 54.4 °C |
| Hot case 95th percentile | 61.2 °C (margin +3.8 K) |
| Hot case max over runs | 63.9 °C |
| Cold case 5th percentile of min Tj | 0.5 °C (margin +10.5 K) |
| Runs exceeding 65 °C | 0.0 % |
| Runs below −10 °C | 0.0 % |

![mc](figures/03_monte_carlo_tornado.png)

Tornado ranking (peak-Tj swing over each parameter's range, one at a time):

| Parameter | Swing [K] |
|---|---|
| Peak power (+/-10 %) | 11.0 |
| Absorptivity alpha (0.20-0.32) | 7.0 |
| Contact conductance h_c (4000-14000 W/m²·K) | 3.5 |
| Emissivity eps (0.84-0.88) | 1.9 |

![schematic](figures/04_chassis_nodal_schematic.png)

## Model verification
- Energy balance: max relative residual |ΔE_stored − (∫Q_in − ∫Q_out)| / ∫Q_in = 2.3e-15
- Cyclic convergence: max change in peak Tj between orbits 4 and 5 = 0.0081 K
- `tests/test_physics.py`: Stefan–Boltzmann equilibrium, steady-state and transient energy conservation, adiabatic heating = P·t, hand-calc joint ΔT.

## Governing equations
- Node energy: C_i dT_i/dt = Q_i + Σ_j G_ij (T_j − T_i) − ε_i σ A_i (T_i⁴ − T_space⁴)
- Contact: G = h_c A_contact;  bar conduction: G = k A / L
- Radiative equilibrium: T_eq = (Q / (ε σ A) + T_space⁴)^¼

## Key assumptions (representative values, not a flight design)
Radiator area 0.07 m², wall 0.04 m²; solar-projected fraction, albedo/Earth-IR view factors, masses and internal conductances are set in `Config` in `src/thermal_network.py`. FPGA is at 25 W for the entire sunlit period and 8 W in eclipse (worst-case hot duty). Heat-pipe k_eff = 2500 W/m·K on the bus envelope (no dry-out/gravity effects). CadQuery was skipped; geometry is a numpy STL in `cad/`.

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy matplotlib pandas pytest
.venv/bin/python -m pytest -q
.venv/bin/python src/trade_studies.py
.venv/bin/python src/plots.py
.venv/bin/python src/make_readme.py
```
