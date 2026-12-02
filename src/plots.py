"""Publication figures from saved results/ only."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geometry import export as export_stl

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
DPI = 300
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
C_BASE, C_FLT, C_LIM, C_OK = "#c0392b", "#1f6f8b", "#222222", "#2e8b57"
PERIOD, T_SUN = 5400.0, 3480.0


def fig1(S):
    base = pd.read_csv(RES / "timeseries_baseline.csv"); fl = pd.read_csv(RES / "timeseries_full.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    t0 = 4 * PERIOD
    for df, c, lab in ((base, C_BASE, "Baseline"), (fl, C_FLT, "Full flight config")):
        d = df[df.t_s >= t0]; x = (d.t_s - t0) / 60
        ax.plot(x, d["T1_FPGA Junction_C"], color=c, lw=2, label=f"{lab}: FPGA junction")
        ax.plot(x, d["T7_Radiator Plate_C"], color=c, lw=1.2, ls="--", label=f"{lab}: radiator plate")
    ax.axvspan(T_SUN / 60, PERIOD / 60, color="#888", alpha=0.18, label="Eclipse (32 min)")
    ax.axhline(S["requirements"]["T_max_C"], color=C_LIM, ls="-.", lw=1.3, label="65 °C max junction")
    ax.axhline(S["requirements"]["T_min_C"], color=C_LIM, ls=":", lw=1.3, label="-10 °C min junction")
    ax.set(xlabel="Time in orbit 5 (cyclic steady state) [min]", ylabel="Temperature [°C]", xlim=(0, 90),
           title="Cyclic steady-state orbit temperatures, 400 km LEO")
    ax.margins(x=0); ax.set_xlim(0, 90)
    ax.legend(ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(); fig.savefig(FIG / "01_orbit_transient_comparison.png", dpi=DPI); plt.close(fig)


def fig2(S):
    cf = S["configs"]; names = list(cf)
    peak = [cf[n]["peak_junction_C"] for n in names]; mar = [cf[n]["hot_margin_C"] for n in names]
    cold = [cf[n]["cold_margin_C"] for n in names]
    short = [n.replace(" + ", "+\n").replace("High-eps ", "High-ε\n").replace("1 ", "1\n", 1).replace("2 ", "2\n", 1)
             .replace("3 ", "3\n", 1).replace("4 ", "4\n", 1) for n in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5))
    cols = [C_BASE if p > 65 else C_OK for p in peak]
    bars = a.bar(range(4), peak, color=cols, width=0.6)
    a.axhline(65, color=C_LIM, ls="-.", label="65 °C limit")
    for r, p in zip(bars, peak):
        a.text(r.get_x() + r.get_width() / 2, p + 2, f"{p:.1f} °C", ha="center", fontsize=9)
    a.set(xticks=range(4), xticklabels=short, ylabel="Peak FPGA junction [°C]", ylim=(0, max(peak) * 1.15),
          title="Peak junction temperature")
    a.legend(loc="upper right")
    w = 0.38; x = np.arange(4)
    b.bar(x - w / 2, mar, w, color=[C_OK if m >= 0 else C_BASE for m in mar], label="Hot margin (65 − T_peak)")
    b.bar(x + w / 2, cold, w, color="#7f8fa6", label="Cold margin (T_min + 10)")
    b.axhline(0, color=C_LIM, lw=1)
    for xi, m, c in zip(x, mar, cold):
        b.text(xi - w / 2, m + (2 if m >= 0 else -6), f"{m:+.1f}", ha="center", fontsize=8)
        b.text(xi + w / 2, c + 2, f"{c:+.1f}", ha="center", fontsize=8)
    b.set(xticks=x, xticklabels=short, ylabel="Thermal margin [K]", title="Thermal margin vs requirements")
    b.set_ylim(min(mar) * 1.25, max(cold) * 1.45); b.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "02_config_trade_study.png", dpi=DPI); plt.close(fig)


def fig3(S):
    mc = pd.read_csv(RES / "monte_carlo_runs.csv"); tor = pd.read_csv(RES / "tornado.csv")
    M = S["monte_carlo"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    a.hist(mc.peak_junction_C, bins=22, color=C_FLT, alpha=0.85, edgecolor="white")
    a.axvline(M["hot_p95_C"], color=C_BASE, lw=2, label=f"95th pct = {M['hot_p95_C']:.1f} °C")
    a.axvline(65, color=C_LIM, ls="-.", label="65 °C limit")
    a.set(xlabel="Peak FPGA junction temperature [°C]", ylabel="Runs (of 200)", title="Monte Carlo hot case (flight config)")
    a.set_ylim(0, a.get_ylim()[1] * 1.3); a.legend(loc="upper left")
    nom = tor.nominal_C.iloc[0]; t = tor.iloc[::-1]
    y = np.arange(len(t))
    b.barh(y, t.T_high_case_C - nom, left=nom, color=C_BASE, height=0.55, label="Adverse bound")
    lo = np.minimum(t.T_low_case_C, nom)
    b.barh(y, lo - nom, left=nom, color=C_FLT, height=0.55, label="Favorable bound")
    b.axvline(nom, color=C_LIM, lw=1)
    for yi, (_, r) in zip(y, t.iterrows()):
        b.text(max(r.T_high_case_C, r.T_low_case_C) + 0.3, yi, f"{r.swing_K:.1f} K", va="center", fontsize=9)
    labs = [p.replace(" (", "\n(") for p in t.parameter]
    b.set(yticks=y, yticklabels=labs, xlabel="Peak junction temperature [°C]",
          title=f"One-at-a-time sensitivity (nominal {nom:.1f} °C)")
    b.set_xlim(nom - 8, tor.T_high_case_C.max() + 3); b.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "03_monte_carlo_tornado.png", dpi=DPI); plt.close(fig)


def fig4(S):
    export_stl()
    fl = S["flight_flows_W"]; ext = S["flight_node_orbit_extremes_C"]
    fig = plt.figure(figsize=(12, 7)); ax = fig.add_axes([0.0, 0.02, 0.62, 0.95], projection="3d", computed_zorder=False)
    def box(x0, x1, y0, y1, z0, z1, color, alpha):
        v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
        for e in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
            ax.plot(*zip(v[e[0]], v[e[1]]), color=color, lw=1, zorder=2)
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        faces = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[0,3,7,4]]
        ax.add_collection3d(Poly3DCollection([v[f] for f in faces], facecolor=color, alpha=alpha, zorder=1))
    LABELS = []
    def lab(pos, text, color):
        LABELS.append((pos, text, color))
    box(0, 100, 0, 100, 0, 227, "#6c7a89", 0.06)
    box(100, 106, 5, 95, 10, 217, "#2e86c1", 0.35)   # radiator plate
    P = {1: (22, 50, 195), 2: (75, 50, 195), 3: (50, 50, 160), 4: (50, 50, 125),
         5: (50, 50, 85), 6: (95, 25, 55), 7: (106, 50, 140), 8: (50, 50, 25)}
    names = {1: "FPGA\nJunction", 2: "PCB", 3: "Spreader", 4: "TIM\nJoint", 5: "HP / Cond.\nBus",
             6: "Chassis\nWall", 7: "Radiator", 8: "Battery"}
    flows = [(1, 2, "1->2"), (1, 3, "1->3"), (2, 3, "2->3"), (3, 4, "3->4"), (4, 5, "4->5"),
             (5, 6, "5->6"), (6, 7, "6->7"), (6, 8, "6->8")]
    OFF = {'1->2': (-12, 0, 10), '2->3': (8, 0, 5), '1->3': (-22, 0, 0), '6->8': (6, 0, -24), '6->7': (10, 0, 0), '5->6': (10, 0, -6)}
    for i, j, k in flows:
        a, b = np.array(P[i], float), np.array(P[j], float); q = fl[k]
        s, e = (a, b) if q >= 0 else (b, a)
        d = e - s
        ax.quiver(*s, *d, color="#d35400", lw=2.2, arrow_length_ratio=0.12, zorder=4)
        m = (a + b) / 2 + np.array(OFF.get(k, (0, 0, 0)), float)
        lab(m, f"{abs(q):.1f} W", "#a04000")
    for n, p in P.items():
        ax.scatter(*p, s=420, color="#1f6f8b", edgecolor="k", zorder=6)
        ax.text(p[0], p[1], p[2], str(n), color="white", ha="center", va="center", fontsize=9, fontweight="bold", zorder=7)
    # radiative rejection arrows
    ax.quiver(106, 50, 140, 40, 0, 0, color="#c0392b", lw=3, arrow_length_ratio=0.25, zorder=4)
    lab((160, 50, 125), f"Radiator\n{fl['rad_radiator']:.1f} W", "#c0392b")
    ax.quiver(100, 25, 40, 35, 0, 0, color="#c0392b", lw=2, arrow_length_ratio=0.3, zorder=4)
    lab((125, 25, 20), f"Wall\n{fl['rad_wall']:.1f} W", "#c0392b")
    eb = S["flight_energy_balance_W"]
    ax.quiver(150, 50, 185, -42, 0, -37, color="#d4a017", lw=3, arrow_length_ratio=0.25, zorder=4)
    lab((150, 50, 198), f"Absorbed\n{eb['env_radiator_W']:.1f} W", "#8a6d00")
    ax.quiver(180, 25, 100, -82, 0, -42, color="#d4a017", lw=3, arrow_length_ratio=0.25, zorder=4)
    lab((180, 25, 114), f"Absorbed\n{eb['env_wall_W']:.1f} W", "#8a6d00")
    ax.set(xlabel="x [mm]", ylabel="y [mm]", zlabel="z [mm]", xlim=(0, 200), ylim=(0, 100), zlim=(0, 227))
    ax.set_box_aspect((2, 1, 2.27)); ax.view_init(18, -58)
    ax.set_title("2U avionics chassis — thermal nodes & orbit-averaged heat flow (full flight config)", fontsize=10)
    from mpl_toolkits.mplot3d import proj3d
    fig.canvas.draw()
    for pos, text, color in LABELS:
        x2, y2, _ = proj3d.proj_transform(*pos, ax.get_proj())
        ax.annotate(text, (x2, y2), ha="center", va="center", fontsize=9, fontweight="bold", color=color,
                    bbox=dict(fc="white", ec=color, lw=0.8, boxstyle="round,pad=0.25", alpha=1.0), zorder=20)
    # side table
    tax = fig.add_axes([0.62, 0.12, 0.37, 0.76]); tax.axis("off")
    rows = [[str(n), names[n].replace("\n", " "), f"{ext[nm][0]:.0f} / {ext[nm][1]:.0f}"]
            for n, nm in zip(range(1, 9), ext)]
    tb = tax.table(cellText=rows, colLabels=["#", "Node", "T min / max [°C]"], loc="upper center",
                   cellLoc="left", colWidths=[0.1, 0.55, 0.35])
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.6)
    tax.text(0.0, 0.18, "Orange arrows: conductive heat flow [W].\nRed arrows: radiation to 3 K space.\nGold arrows: absorbed solar + albedo\n+ Earth IR on wall / radiator.\nAll values orbit-averaged, final orbit.",
             fontsize=8.5, va="top")
    tax.text(0.0, 0.45, "Orbit-averaged energy balance [W]\n"
             f"  FPGA {eb['fpga_avg_W']:.2f} + battery {eb['battery_W']:.2f}  (internal)\n"
             f"+ absorbed wall {eb['env_wall_W']:.2f} + radiator {eb['env_radiator_W']:.2f}  (external)\n"
             f"= {eb['total_in_W']:.2f} W in\n"
             f"vs {eb['total_radiated_W']:.2f} W radiated (wall + radiator)",
             fontsize=9, va="top", family="monospace", bbox=dict(fc="#fff8dc", ec="#d4a017", pad=6))
    fig.savefig(FIG / "04_chassis_nodal_schematic.png", dpi=DPI); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    S = json.loads((RES / "summary_metrics.json").read_text())
    fig1(S); fig2(S); fig3(S); fig4(S); print("figures written")
