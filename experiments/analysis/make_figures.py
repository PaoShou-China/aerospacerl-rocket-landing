"""Generate classic, austere IEEE TAES / JGCD scholarly vector PDF figures.

Aesthetic conventions (old-school aerospace control journal style):
  - Pure white backgrounds, sharp rectangular frames (zero rounded pill boxes).
  - Print-safe high-contrast palette: black (#000000), charcoal (#404040),
    classic dark navy (#003366), and muted crimson (#8B1A1A).
  - Closed 4-spine axes with inward ticks on all sides, sharp-corner legends,
    distinct line styles and bar hatching for full monochrome legibility.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Polygon
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taes_style import apply_taes_style, COLORS, DOUBLE_COL_W, save_fig

apply_taes_style()

PROJ_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = Path(__file__).resolve().parents[4] / "aerospace-rl-benchmark"
FIG_DIR = PROJ_ROOT / "manuscript" / "images" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_BLK   = COLORS["text"]
C_DARK  = COLORS["classical"]
C_MID   = COLORS["classical"]
C_GRID  = COLORS["grid"]
C_NAVY  = COLORS["proposed"]
C_TEAL  = COLORS["secondary"]
C_AMBER = COLORS["rl_prior"]
C_CRIM  = COLORS["constraint"]
C_PANEL = COLORS["panel_bg"]
C_BG    = COLORS["bg"]


def make_fig1_framework():
    """Fig. 1: Unified IEEE TAES closed-loop architecture of AeroGate."""
    import math

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 2.85))
    ax.set_xlim(0, 118)
    ax.set_ylim(0, 48)
    ax.axis("off")

    C_ICE = "#EEF3F8"
    C_TEAL_BG = "#EDF6F8"

    def arr(x1, y1, x2, y2, col=C_BLK, ls="-", lw=1.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>,head_length=4.5,head_width=2.5",
                                     color=col, linestyle=ls, linewidth=lw, zorder=5))

    def ortho(pts, col=C_BLK, ls="-", lw=1.0):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs[:-1], ys[:-1], color=col, linestyle=ls, linewidth=lw, zorder=5)
        arr(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], col=col, ls=ls, lw=lw)

    def node(cx, cy, r, sym, ec=C_BLK, fc=C_BG):
        ax.add_patch(Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=5))
        ax.text(cx, cy, sym, fontsize=10.5, fontweight="bold", color=ec, ha="center", va="center", zorder=6)

    # Outer dashed controller enclosure
    ax.add_patch(Rectangle((7.2, 6.6), 73.2, 39.6, facecolor=C_PANEL,
                           edgecolor=C_DARK, linewidth=0.85, linestyle="--", zorder=1))
    ax.text(43.8, 45.2, "Proposed AeroGate Controller (40 Hz Online)", fontsize=9.5,
            fontweight="bold", color=C_BLK, ha="center", va="top", zorder=2)

    # ---- 1. Top Branch: Nominal GNC Prior ----
    ax.add_patch(Rectangle((9.0, 34.4), 34.0, 8.0, facecolor=C_BG,
                           edgecolor=C_DARK, linewidth=0.95, zorder=3))
    ax.text(26.0, 39.8, "Nominal GNC Prior", fontsize=9.0, fontweight="bold",
            color=C_DARK, ha="center", va="center", zorder=4)
    ax.text(26.0, 36.4, r"3-D ZEM/ZEV  $\pi_{\mathrm{GNC}}(o_t)$", fontsize=8.3,
            color=C_DARK, ha="center", va="center", zorder=4)

    # ---- 2. Middle Branch (CORE 1): Causal History Encoder ----
    ax.add_patch(Rectangle((9.0, 20.6), 34.0, 11.8, facecolor=C_ICE,
                           edgecolor=C_NAVY, linewidth=1.45, zorder=3))
    ax.add_patch(Rectangle((9.0, 29.5), 9.6, 2.9, facecolor=C_NAVY, edgecolor=C_NAVY, lw=0.5, zorder=4))
    ax.text(13.8, 30.95, "CORE 1", fontsize=8.0, fontweight="bold", color=C_BG,
            ha="center", va="center", zorder=5)
    ax.text(19.6, 30.95, "Causal History Encoder", fontsize=8.6, fontweight="bold",
            color=C_NAVY, ha="left", va="center", zorder=4)
    for k, bx in enumerate([10.4, 12.6, 14.8, 17.0, 19.2]):
        bh = 2.2 + 0.35 * k
        fc_b = C_NAVY if k == 4 else "#AFC6DF"
        ax.add_patch(Rectangle((bx, 21.8), 1.6, bh, facecolor=fc_b, edgecolor=C_NAVY, lw=0.55, zorder=4))
    ax.text(15.6, 27.4, r"$W_t=(o,a)_{t-H+1:t}$", fontsize=8.0, color=C_NAVY, ha="center", va="center", zorder=4)
    arr(21.4, 24.0, 24.2, 24.0, col=C_NAVY, lw=0.95)
    ax.text(33.4, 26.1, r"$E_\phi(W_t)\!\to\! z_t^{\mathrm{wind}}$", fontsize=8.4,
            fontweight="bold", color=C_NAVY, ha="center", va="center", zorder=4)
    ax.text(33.4, 22.6, "Infers wind wrench", fontsize=8.0, color=C_DARK, ha="center", va="center", zorder=4)

    # Residual Policy block
    ax.add_patch(Rectangle((48.8, 21.6), 19.0, 9.8, facecolor=C_BG,
                           edgecolor=C_BLK, linewidth=1.0, zorder=3))
    ax.text(58.3, 28.8, "Residual Policy", fontsize=9.0, fontweight="bold",
            color=C_BLK, ha="center", va="center", zorder=4)
    ax.text(58.3, 25.4, r"$\pi_\theta(o_t, z_t^{\mathrm{wind}})$", fontsize=8.5,
            color=C_DARK, ha="center", va="center", zorder=4)
    ax.text(58.3, 22.8, "(zero-init output)", fontsize=8.0, color=C_DARK, ha="center", va="center", zorder=4)

    # ---- 3. Bottom Branch (CORE 2): Phase-Adaptive Gate ----
    ax.add_patch(Rectangle((9.0, 8.0), 34.0, 10.8, facecolor=C_TEAL_BG,
                           edgecolor=C_TEAL, linewidth=1.45, zorder=3))
    ax.add_patch(Rectangle((9.0, 15.9), 9.6, 2.9, facecolor=C_TEAL, edgecolor=C_TEAL, lw=0.5, zorder=4))
    ax.text(13.8, 17.35, "CORE 2", fontsize=8.0, fontweight="bold", color=C_BG,
            ha="center", va="center", zorder=5)
    ax.text(19.6, 17.35, "Phase-Adaptive Gate", fontsize=8.6, fontweight="bold",
            color=C_TEAL, ha="left", va="center", zorder=4)
    gx0, gy0, gw, gh = 10.6, 10.6, 12.2, 4.4
    ax.plot([gx0, gx0 + gw], [gy0, gy0], color=C_BLK, lw=0.7, zorder=4)
    ax.plot([gx0, gx0], [gy0, gy0 + gh], color=C_BLK, lw=0.7, zorder=4)
    hs = np.linspace(0, 1, 40)
    sig_h = 1.0 / (1.0 + np.exp(-(hs - 0.42) / 0.12))
    sig_t = 1.0 / (1.0 + np.exp(-(hs - 0.08) / 0.025))
    y_fin = gy0 + gh * (0.25 + 0.65 * sig_h) * sig_t
    y_gim = gy0 + gh * (0.78 - 0.28 * sig_h) * sig_t
    ax.plot(gx0 + gw * hs, y_fin, color=C_NAVY, lw=1.2, zorder=5)
    ax.plot(gx0 + gw * hs, y_gim, color=C_TEAL, ls="--", lw=1.2, zorder=5)
    ax.text(gx0 + gw * 0.5, gy0 - 0.5, r"Alt. $h$ (pad$\to$0)", fontsize=8.0, color=C_DARK, ha="center", va="top", zorder=5)
    ax.text(33.2, 13.8, r"$\Lambda(h_t, c_{\mathrm{pad},t})$", fontsize=8.5,
            fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=4)
    ax.text(33.2, 10.4, r"Taper aloft; $\Lambda\!\equiv\!0$ on pad", fontsize=8.0,
            color=C_DARK, ha="center", va="center", zorder=4)

    # Multiplier & Summing Junction
    node(75.0, 26.5, 2.3, r"$\odot$", ec=C_TEAL, fc=C_TEAL_BG)
    node(75.0, 38.4, 2.3, r"$+$", ec=C_BLK, fc=C_BG)

    # ---- 4. Right Side: 6-DoF Rocket Booster Plant Schematic ----
    px, py, pw, ph = 85.2, 8.0, 30.0, 38.2
    ax.add_patch(Rectangle((px, py), pw, ph, facecolor=C_BG,
                           edgecolor=C_BLK, linewidth=1.05, zorder=3))
    ax.text(px + pw / 2, py + ph - 1.4, "6-DoF Booster Plant", fontsize=9.0,
            fontweight="bold", color=C_BLK, ha="center", va="top", zorder=4)
    ax.text(px + pw / 2, py + ph - 4.4, "Aero–propulsive & contact", fontsize=8.0,
            color=C_DARK, ha="center", va="top", zorder=4)

    cx_r, cy_r = 103.0, 24.8
    th_r = math.radians(-10.0)
    c_r, s_r = math.cos(th_r), math.sin(th_r)
    def rot_pt(dx, dy):
        return (cx_r + dx * c_r - dy * s_r, cy_r + dx * s_r + dy * c_r)

    body_pts = [rot_pt(-1.3, -7.2), rot_pt(1.3, -7.2), rot_pt(1.3, 7.4), rot_pt(-1.3, 7.4)]
    ax.add_patch(Polygon(body_pts, closed=True, facecolor=C_PANEL, edgecolor=C_BLK, lw=0.95, zorder=5))
    band_pts = [rot_pt(-1.3, 5.2), rot_pt(1.3, 5.2), rot_pt(1.3, 7.4), rot_pt(-1.3, 7.4)]
    ax.add_patch(Polygon(band_pts, closed=True, facecolor=C_DARK, edgecolor=C_BLK, lw=0.7, zorder=6))
    for side in (-1, 1):
        fp = [rot_pt(side * 1.3, 5.8), rot_pt(side * 3.1, 6.2), rot_pt(side * 3.1, 5.0), rot_pt(side * 1.3, 5.0)]
        ax.add_patch(Polygon(fp, closed=True, facecolor=C_NAVY, edgecolor=C_BLK, lw=0.65, zorder=6))
    for side in (-1, 1):
        ax.plot([rot_pt(side * 1.2, -5.0)[0], rot_pt(side * 3.6, -9.0)[0]],
                [rot_pt(side * 1.2, -5.0)[1], rot_pt(side * 3.6, -9.0)[1]],
                color=C_BLK, lw=1.1, zorder=5)
    plume = [rot_pt(-0.85, -7.2), rot_pt(0.85, -7.2), rot_pt(0.25, -11.0), rot_pt(-0.25, -11.0)]
    ax.add_patch(Polygon(plume, closed=True, facecolor=C_AMBER, edgecolor=C_CRIM, lw=0.65, alpha=0.85, zorder=4))
    ax.add_patch(Rectangle((92.6, 11.2), 19.6, 1.5, facecolor=C_GRID, edgecolor=C_BLK, lw=0.85, zorder=5))
    ax.text(102.4, 9.6, "Pad (2 s hold)", fontsize=8.0, fontweight="bold", color=C_BLK, ha="center", va="center", zorder=5)

    for wy, wl in [(32.2, 7.4), (28.4, 8.8), (24.6, 7.6), (20.8, 5.6)]:
        arr(86.4, wy, 86.4 + wl, wy, col=C_CRIM, lw=1.1)
    ax.text(91.4, 36.4, "Unmeasured\nWind Shear", fontsize=8.0, fontweight="bold",
            color=C_CRIM, ha="center", va="center", zorder=6)
    ax.text(110.2, 31.4, "Grid\nfins", fontsize=8.0, color=C_NAVY, ha="center", va="center", zorder=6)
    ax.text(110.4, 17.5, "TVC", fontsize=8.0, fontweight="bold", color=C_CRIM, ha="center", va="center", zorder=6)

    # ---- 5. Signal Flow Arrows ----
    arr(43.0, 38.4, 72.6, 38.4)
    ax.text(57.8, 39.3, r"Nominal prior $a_t^{\mathrm{GNC}}$", fontsize=8.4, color=C_DARK, ha="center", va="bottom")

    arr(43.0, 26.5, 48.7, 26.5, col=C_NAVY, lw=1.1)
    ax.text(45.8, 27.6, r"$z_t^{\mathrm{wind}}$", fontsize=8.4, fontweight="bold", color=C_NAVY, ha="center", va="bottom")

    arr(67.8, 26.5, 72.6, 26.5)
    ax.text(70.2, 27.6, r"$u_t$", fontsize=8.5, color=C_BLK, ha="center", va="bottom")

    ortho([(43.0, 13.4), (75.0, 13.4), (75.0, 24.1)], col=C_TEAL, lw=1.2)
    ax.text(59.0, 14.3, r"Adaptive authority $\Lambda_t$", fontsize=8.4,
            fontweight="bold", color=C_TEAL, ha="center", va="bottom")

    arr(75.0, 28.9, 75.0, 36.0, col=C_TEAL, lw=1.1)
    ax.text(76.2, 32.4, r"$\Delta a_t$", fontsize=8.5, fontweight="bold", color=C_TEAL, ha="left", va="center")

    arr(77.4, 38.4, 85.1, 38.4, lw=1.2)
    ax.text(81.2, 39.4, r"$a_t$", fontsize=9.0, fontweight="bold", color=C_BLK, ha="center", va="bottom")

    ortho([(115.2, 24.0), (116.8, 24.0), (116.8, 2.4), (3.4, 2.4), (3.4, 38.4), (8.9, 38.4)], ls="--", lw=1.0)
    ax.plot(3.4, 26.5, marker="o", ms=2.8, color=C_BLK, zorder=6)
    ax.plot(3.4, 13.4, marker="o", ms=2.8, color=C_BLK, zorder=6)
    arr(3.4, 26.5, 8.9, 26.5, ls="--", lw=1.0)
    arr(3.4, 13.4, 8.9, 13.4, ls="--", lw=1.0)
    ax.text(60.0, 3.2, r"Noisy 30-D inertial & actuator feedback $(o_t, a_{t-1})$ — zero wind sensor",
            fontsize=8.5, color=C_BLK, ha="center", va="bottom")

    out = FIG_DIR / "fig1_framework.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"[saved] {out}")


def make_fig2_wind_and_pilot():
    """Fig. 3 in manuscript: KXMR profiles, CPER 20 Hz turbulence, EXP-000 diagnosis."""
    wdir = BENCH_ROOT / "environments" / "rocket" / "weather"
    heights = np.arange(0, 1501, 5)
    splits = {
        "train": (range(2018, 2022), C_DARK, "-",  "KXMR-train"),
        "dev":   (range(2022, 2024), C_NAVY, "--", "KXMR-dev"),
        "test":  (range(2024, 2025), C_CRIM, "-.", "KXMR-test"),
    }
    prof = {k: [] for k in splits}
    with (wdir / "kxmr.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            yr = int(r["utc"][:4])
            lv = np.asarray(r["levels"])
            spd = np.linalg.norm(lv[:, 1:3], axis=1)
            interp_spd = np.interp(heights, lv[:, 0], spd)
            for k, (yrs, _, _, _) in splits.items():
                if yr in yrs:
                    prof[k].append(interp_spd)

    with np.load(wdir / "cper.npz", allow_pickle=False) as z:
        dates = [u[:10] for u in z["utc"].tolist()]
        idx_cper = dates.index("2025-04-21")
        sonic = z["series"][idx_cper]
        t_cper = np.arange(len(sonic)) / 20.0
        cper_h = np.linalg.norm(sonic[:, :2], axis=1)
        cper_w = sonic[:, 2]

    exp0 = PROJ_ROOT / "experiments" / "results" / "EXP-000"
    p_calm = json.loads((exp0 / "pilot_zem_calm.json").read_text())
    p_kxmr = json.loads((exp0 / "pilot_zem_kxmr_dev_d03.json").read_text())
    p_cper = json.loads((exp0 / "pilot_zem_cper_20250421.json").read_text())
    p_eg   = json.loads((exp0 / "pilot_eguid_kxmr_dev_d03.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_W, 2.25), gridspec_kw={"width_ratios": [1.05, 1.15, 1.18]})

    # Panel (a)
    ax = axes[0]
    for k, (_, col, ls, lbl) in splits.items():
        arr_k = np.stack(prof[k], axis=0)
        mean = arr_k.mean(axis=0)
        p90 = np.percentile(arr_k, 90, axis=0)
        p10 = np.percentile(arr_k, 10, axis=0)
        ax.plot(mean, heights, color=col, ls=ls, lw=1.45 if k != "train" else 1.25, label=lbl)
        if k == "test":
            ax.fill_betweenx(heights, p10, p90, color=C_CRIM, alpha=0.12, label="test 10–90%")
    ax.axhline(450, color=C_BLK, ls=":", lw=0.9)
    ax.text(0.8, 490, "450 m shear", fontsize=8.0, color=C_BLK, ha="left",
            bbox=dict(boxstyle="square,pad=0.08", facecolor=C_BG, edgecolor="none"))
    ax.set_xlabel("Wind Speed (m/s)")
    ax.set_ylabel("Altitude AGL (m)")
    ax.set_title("(a) KXMR Soundings")
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 1200)
    ax.legend(loc="lower right", fontsize=8.0, borderpad=0.3, handlelength=1.6, labelspacing=0.25)

    # Panel (b)
    ax = axes[1]
    ax.plot(t_cper, cper_h, color=C_NAVY, lw=0.95, label=r"Horiz. $|v_{xy}|$")
    ax.plot(t_cper, cper_w, color=C_TEAL, lw=0.85, ls="--", label=r"Vert. $v_z$")
    ax.axhline(0, color=C_DARK, lw=0.65, ls=":")
    ax.set_xlabel("Time (s) [20 Hz Sonic]")
    ax.set_ylabel("Wind Velocity (m/s)")
    ax.set_title("(b) CPER 2025-04-21")
    ax.set_xlim(0, 60)
    ax.set_ylim(-5.5, 26.0)
    ax.legend(loc="upper right", fontsize=8.0, borderpad=0.3, handlelength=1.6, labelspacing=0.25)

    # Panel (c): print-safe grouped bar chart
    ax = axes[2]
    labels = ["PDG\nCalm", "PDG\nKXMR", "PDG\nCPER", "E-G.\nKXMR"]
    xy_vals = [p_calm["mean_final_xy_m"], p_kxmr["mean_final_xy_m"], p_cper["mean_final_xy_m"], p_eg["mean_final_xy_m"]]
    tilt_vals = [p_calm["mean_max_tilt_deg"], p_kxmr["mean_max_tilt_deg"], p_cper["mean_max_tilt_deg"], p_eg["mean_max_tilt_deg"]]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w/2, xy_vals, width=w, color=C_NAVY, edgecolor=C_BLK, linewidth=0.65, label="Miss (m)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_CRIM)
    b2 = ax2.bar(x + w/2, tilt_vals, width=w, color=C_BG, edgecolor=C_CRIM, linewidth=0.85, hatch="///", label="Tilt (deg)")
    ax.axhline(26.0, color=C_CRIM, ls="--", lw=1.0)
    ax.text(3.42, 32.0, "26 m pad", fontsize=8.0, color=C_CRIM, ha="right",
            bbox=dict(boxstyle="square,pad=0.06", facecolor=C_BG, edgecolor="none"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Miss Distance (m)", color=C_NAVY)
    ax2.set_ylabel("Peak Tilt (deg)", color=C_CRIM)
    ax2.tick_params(axis="y", colors=C_CRIM, direction="in", width=0.65, length=3.0)
    ax.set_ylim(0, 290)
    ax2.set_ylim(0, 180)
    ax.set_title("(c) Pilot Failure Modes")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax2.grid(False)
    ax.legend([b1, b2], ["Miss (m)", "Tilt (deg)"], loc="upper left", fontsize=8.0, borderpad=0.3, handlelength=1.4)

    fig.tight_layout(w_pad=0.9)
    out = FIG_DIR / "fig2_wind_and_pilot.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"[saved] {out}")


def make_fig3_gate_and_latency():
    """Fig. 6 in manuscript (two-column): Phase gate + E6 latency in classic IEEE style."""
    h = np.linspace(0, 300, 600)
    sig_hi = 1.0 / (1.0 + np.exp(-(h - 80.0) / 25.0))
    sig_touch = 1.0 / (1.0 + np.exp(-(h - 1.5) / 0.5))
    lam_fin = (0.40 * sig_hi + 0.15 * (1.0 - sig_hi)) * sig_touch
    lam_gim = (0.25 * sig_hi + 0.35 * (1.0 - sig_hi)) * sig_touch
    lam_thr = 0.25 * sig_touch
    lam_ign = 0.10 * sig_touch

    e6 = json.loads((PROJ_ROOT / "experiments" / "results" / "EXP-006" / "e6_latency.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.35), gridspec_kw={"width_ratios": [1.22, 1.0]})

    ax = axes[0]
    ax.plot(h, lam_fin, color=C_BLK,  lw=1.4, ls="-",  label=r"Grid fins $\Lambda_{\mathrm{fin}}$ (0.40$\to$0.15)")
    ax.plot(h, lam_gim, color=C_NAVY, lw=1.4, ls="--", label=r"TVC gimbal $\Lambda_{\mathrm{gim}}$ (0.25$\to$0.35)")
    ax.plot(h, lam_thr, color=C_CRIM, lw=1.2, ls="-.", label=r"Throttle $\Lambda_{\mathrm{thr}}$ (0.25)")
    ax.plot(h, lam_ign, color=C_MID,  lw=1.1, ls=":",  label=r"Ignition $\Lambda_{\mathrm{ign}}$ (0.10)")
    ax.axvline(80.0, color=C_DARK, ls="--", lw=0.7)
    ax.text(84, 0.425, r"$h_{\mathrm{tr}}=80$ m", fontsize=7.2, color=C_BLK)
    ax.axvspan(0, 3.0, facecolor=C_FILL2, hatch="xxx", edgecolor=C_DARK, linewidth=0.4,
               label=r"Touchdown cutoff ($\Lambda=0$ on pad)")
    ax.set_xlabel("Altitude Above Pad $h$ (m)")
    ax.set_ylabel(r"Residual Authority $\Lambda_i(h)$")
    ax.set_title("(a) Physics-Guided Phase-Adaptive Gate")
    ax.set_xlim(0, 260)
    ax.set_ylim(-0.01, 0.47)
    ax.grid(True, linestyle=":", color=C_GRID, lw=0.55)
    ax.legend(loc="center right", fontsize=6.7, borderpad=0.35, handlelength=2.0)

    ax = axes[1]
    cats = ["Residual PPO\n(CPU)", "AeroGate\n(CPU)", "AeroGate\n(GPU)", "Convex-PDG\n(SOCP CPU)"]
    means = [
        e6["residual_ppo (H=1, fixed)"]["cpu"]["mean_ms"],
        e6["PAR-HWE (H=16, adaptive)"]["cpu"]["mean_ms"],
        e6["PAR-HWE (H=16, adaptive)"]["cuda"]["mean_ms"],
        5.62,
    ]
    p99s = [
        e6["residual_ppo (H=1, fixed)"]["cpu"]["p99_ms"],
        e6["PAR-HWE (H=16, adaptive)"]["cpu"]["p99_ms"],
        e6["PAR-HWE (H=16, adaptive)"]["cuda"]["p99_ms"],
        10.15,
    ]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w/2, means, width=w, color=C_NAVY, edgecolor=C_BLK, linewidth=0.6, label="Mean latency (ms)")
    ax.bar(x + w/2, p99s, width=w, color="white", edgecolor=C_BLK, linewidth=0.65, hatch="///", label="99th-pct latency (ms)")
    for xi, m, p in zip(x, means, p99s):
        ax.text(xi - w/2, m + 0.18, f"{m:.2f}", ha="center", va="bottom", fontsize=6.6, color=C_BLK)
        ax.text(xi + w/2, p + 0.18, f"{p:.2f}", ha="center", va="bottom", fontsize=6.6, color=C_BLK)
    ax.text(0.03, 0.72, "40 Hz budget = 25.0 ms\nAeroGate: 6.4x faster\nthan Convex-PDG (CPU)",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=C_BLK,
            bbox=dict(boxstyle="square,pad=0.3", facecolor="white", edgecolor=C_BLK, lw=0.65))
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.8)
    ax.set_ylabel("Per-Step Inference Time (ms)")
    ax.set_title("(b) E6 Single-Step Control Latency")
    ax.set_ylim(0, 12.2)
    ax.grid(True, axis="y", linestyle=":", color=C_GRID, lw=0.55)
    ax.legend(loc="upper left", fontsize=6.7, borderpad=0.35)

    fig.tight_layout(w_pad=1.1)
    out = FIG_DIR / "fig3_gate_and_latency.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[saved] {out}")


if __name__ == "__main__":
    make_fig1_framework()
    make_fig2_wind_and_pilot()
    # Note: fig3_gate_and_latency.pdf is generated by generate_all_real_figures.py
