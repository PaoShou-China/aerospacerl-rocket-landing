"""Generate Fig. 8: Classic IEEE TAES 4-panel paired 6-DoF closed-loop time-history
mechanism comparison under held-out KXMR-test wind shear + Dryden gusts.

Uses 100% real simulator trajectories recorded on matched seed=101 (env 0):
  - Convex-PDG (SOCP-MPC): RL_SOTA_V2_S11/convex_pdg_v2_e2_kxmr_test.traj.json
  - 3-D ZEM/ZEV Guidance:  RL_CAMPAIGN_S11/zem_zev_v1_tuned_e2_kxmr_test.traj.json
  - GRU-Residual-PPO:      RL_SOTA_V2_S11/gru_residual_ppo_e2_kxmr_test.traj.json
  - AeroGate (Proposed):   RL_SOTA_V2_S11/par_hwe_e2_kxmr_test.traj.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ_ROOT = Path(__file__).resolve().parents[2]
RES_V2 = PROJ_ROOT / "experiments" / "results" / "RL_SOTA_V2_S11"
RES_S11 = PROJ_ROOT / "experiments" / "results" / "RL_CAMPAIGN_S11"
FIG_DIR = PROJ_ROOT / "manuscript" / "images" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Classic IEEE TAES / JGCD scholarly style (matches make_figures.py)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.labelsize": 8.4,
    "axes.titlesize": 8.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.75,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.25,
    "legend.frameon": True,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "#222222",
    "legend.fancybox": False,
    "savefig.facecolor": "white",
})

C_BLK = "#111111"
C_NAVY = "#1B365D"
C_RED = "#A61C1C"
C_TEAL = "#2E6B5E"
C_GRAY = "#666666"
C_GRID = "#D8D8D8"


def load_first_episode(path: Path):
    """Load trajectory JSON and truncate cleanly at first auto-reset jump."""
    d = json.loads(path.read_text())
    p = np.asarray(d["p"], dtype=float)
    v = np.asarray(d["v"], dtype=float)
    tilt = np.asarray(d["tilt"], dtype=float)
    act = np.asarray(d["act"], dtype=float)
    wind = np.asarray(d["wind"], dtype=float)
    pad = np.asarray(d["pad"], dtype=float)

    h = np.maximum(p[:, 2] - 0.65, 0.0)
    # Truncate at first upward altitude jump > 100 m (env auto-reset)
    end = len(h)
    for i in range(1, len(h)):
        if h[i] - h[i - 1] > 100.0:
            end = i
            break
    t = np.arange(end) * 0.025  # 40 Hz
    return {
        "t": t,
        "h": h[:end],
        "p_xy": np.linalg.norm(p[:end, :2], axis=-1),
        "vz": -v[:end, 2],
        "tilt": np.degrees(tilt[:end]),
        "act": act[:end],
        "wind_xy": np.linalg.norm(wind[:end, :2], axis=-1),
        "pad": pad[:end],
    }


def compute_gate_curves(h: np.ndarray, pad: np.ndarray):
    sig_hi = 1.0 / (1.0 + np.exp(-(h - 80.0) / 25.0))
    sig_td = (1.0 - (pad > 0.5).astype(float)) / (1.0 + np.exp(-(h - 1.5) / 0.5))
    lam_fin = (0.40 * sig_hi + 0.15 * (1.0 - sig_hi)) * sig_td
    lam_gim = (0.25 * sig_hi + 0.35 * (1.0 - sig_hi)) * sig_td
    return lam_fin, lam_gim


def main():
    traces = {
        "AeroGate (Ours)": (
            load_first_episode(RES_V2 / "par_hwe_e2_kxmr_test.traj.json"),
            dict(color=C_NAVY, ls="-", lw=1.45, zorder=5),
        ),
        "GRU-Residual-PPO": (
            load_first_episode(RES_V2 / "gru_residual_ppo_e2_kxmr_test.traj.json"),
            dict(color=C_TEAL, ls="--", lw=1.20, zorder=4),
        ),
        "Convex-PDG (SOCP)": (
            load_first_episode(RES_V2 / "convex_pdg_v2_e2_kxmr_test.traj.json"),
            dict(color=C_RED, ls="-.", lw=1.20, zorder=3),
        ),
    }
    zem_path = RES_S11 / "zem_zev_v1_tuned_e2_kxmr_test.traj.json"
    if zem_path.exists():
        traces["3-D ZEM/ZEV"] = (
            load_first_episode(zem_path),
            dict(color=C_GRAY, ls=":", lw=1.15, zorder=2),
        )

    fig, axes = plt.subplots(2, 2, figsize=(7.10, 3.80), sharex=True)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    t_max = max(tr["t"][-1] for tr, _ in traces.values())
    ag = traces["AeroGate (Ours)"][0]

    # Find transition h_tr = 80 m and pad contact times
    idx_tr = np.where(ag["h"] <= 80.0)[0]
    t_tr = float(ag["t"][idx_tr[0]]) if len(idx_tr) > 0 else None
    gru = traces["GRU-Residual-PPO"][0]
    idx_pad = np.where(gru["pad"] > 0.5)[0]
    t_pad = float(gru["t"][idx_pad[0]]) if len(idx_pad) > 0 else None

    # Panel (a): Horizontal Miss Distance
    for name, (tr, sty) in traces.items():
        ax_a.plot(tr["t"], tr["p_xy"], label=name, **sty)
    ax_a.axhline(26.0, color=C_BLK, ls="--", lw=0.75, label=r"$R_{\mathrm{pad}}=26\,$m")
    ax_a.set_ylabel(r"Horizontal Offset $\|p_{xy}\|$ (m)")
    ax_a.set_title("(a) Horizontal Offset Under KXMR Shear")
    ax_a.set_ylim(-2.0, 108.0)
    ax_a.grid(True, ls=":", color=C_GRID, lw=0.55)
    ax_a.legend(loc="upper right", ncol=1, borderpad=0.25, handlelength=1.6, fontsize=6.5)

    # Panel (b): Composite Attitude Tilt (degrees)
    for name, (tr, sty) in traces.items():
        ax_b.plot(tr["t"], tr["tilt"], label=name, **sty)
    ax_b.axhline(15.0, color=C_RED, ls=":", lw=0.85, label=r"Fatal ($15^\circ$)")
    ax_b.axhline(5.0, color=C_BLK, ls="--", lw=0.75, label=r"Settling ($5^\circ$)")
    ax_b.set_ylabel(r"Composite Tilt $\vartheta$ (deg)")
    ax_b.set_title("(b) Coupled 6-DoF Attitude Response")
    ax_b.set_ylim(-0.5, 17.5)
    ax_b.grid(True, ls=":", color=C_GRID, lw=0.55)
    ax_b.legend(loc="upper right", ncol=2, borderpad=0.25, columnspacing=0.6, handlelength=1.5, fontsize=6.4)

    # Panel (c): Descent Speed & Unmeasured Crosswind
    for name, (tr, sty) in traces.items():
        ax_c.plot(tr["t"], tr["vz"], label=name, **sty)
    ax_c.axhline(6.0, color=C_RED, ls=":", lw=0.85, label=r"Fatal ($6\,$m/s)")
    ax_c.set_xlabel("Flight Time $t$ (s)")
    ax_c.set_ylabel(r"Descent Speed $-v_z$ (m/s)")
    ax_c.set_title("(c) Vertical Braking & Unmeasured Wind")
    ax_c.set_ylim(-3.0, 102.0)
    ax_c.grid(True, ls=":", color=C_GRID, lw=0.55)
    ax_c2 = ax_c.twinx()
    ax_c2.plot(ag["t"], ag["wind_xy"], color="#777777", ls="-", lw=0.95, alpha=0.85, label=r"Wind $\|v_{w,xy}\|$")
    ax_c2.fill_between(ag["t"], 0, ag["wind_xy"], color="#BBBBBB", alpha=0.18)
    ax_c2.set_ylabel(r"Crosswind $\|v_{w,xy}\|$ (m/s)", color="#555555")
    ax_c2.tick_params(axis="y", colors="#555555", direction="in")
    ax_c2.set_ylim(0, 22.0)

    # Panel (d): Smoothed TVC Gimbal Effort & AeroGate Phase-Adaptive Gate
    kern = np.ones(12) / 12.0
    for name, (tr, sty) in traces.items():
        gim_norm = np.linalg.norm(tr["act"][:, 5:7], axis=-1)
        gim_sm = np.convolve(gim_norm, kern, mode="same")
        ax_d.plot(tr["t"], gim_sm, label=name, **sty)
    lam_fin, lam_gim = compute_gate_curves(ag["h"], ag["pad"])
    ax_d2 = ax_d.twinx()
    ax_d2.plot(ag["t"], lam_fin, color=C_BLK, ls="--", lw=1.05, label=r"$\Lambda_{\mathrm{fin}}(h)$")
    ax_d2.plot(ag["t"], lam_gim, color=C_BLK, ls=":", lw=1.05, label=r"$\Lambda_{\mathrm{gim}}(h)$")
    ax_d2.set_ylabel(r"Gate Authority $\Lambda_i(h)$")
    ax_d2.tick_params(axis="y", direction="in")
    ax_d2.set_ylim(-0.02, 0.48)
    ax_d.set_xlabel("Flight Time $t$ (s)")
    ax_d.set_ylabel(r"TVC Gimbal Effort $\|\delta_g\|$ (0.3 s avg)")
    ax_d.set_title("(d) TVC Effort & Phase-Adaptive Gate")
    ax_d.set_ylim(-0.03, 0.85)
    ax_d.grid(True, ls=":", color=C_GRID, lw=0.55)
    ax_d2.legend(loc="upper right", borderpad=0.25, handlelength=1.5, fontsize=6.5)

    # Mark h_tr = 80 m and pad contact across panels
    x_hi = 34.0
    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_xlim(0, x_hi)
        if t_tr is not None:
            ax.axvline(t_tr, color=C_BLK, ls=":", lw=0.75, alpha=0.70)
        if t_pad is not None:
            ax.axvspan(t_pad, x_hi, color="#E4E4E4", alpha=0.50, zorder=0)
    if t_tr is not None:
        ax_d.text(t_tr - 0.5, 0.78, r"$h_{\mathrm{tr}}=80\,$m", ha="right", va="top", fontsize=6.8, color=C_BLK)
    if t_pad is not None:
        ax_d.text(t_pad + 0.3, 0.78, r"$c_{\mathrm{pad}}=1$", ha="left", va="top", fontsize=6.8, color=C_BLK)

    fig.tight_layout(h_pad=0.75, w_pad=1.0)
    out = FIG_DIR / "fig8_time_history_mechanism.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[saved] {out} (t_max={t_max:.1f}s, t_tr={t_tr}, t_pad={t_pad})")


if __name__ == "__main__":
    main()
