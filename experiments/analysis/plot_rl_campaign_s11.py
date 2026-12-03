"""Generate classic IEEE TAES / JGCD scholarly figures from real RTX 3090 RL_CAMPAIGN_S11 data."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "legend.fontsize": 6.5,
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "#000000",
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#000000",
    "pdf.fonttype": 42,
})

RES_DIR = Path(__file__).resolve().parents[1] / "results" / "RL_CAMPAIGN_S11"

METHODS = [
    ("zem_zev_v1_tuned", "ZEM/ZEV-v1"),
    ("zem_zev_v1_dob", "ZEM/ZEV-DOB"),
    ("ppo_scratch", "PPO-Scratch"),
    ("bc_ppo", "BC-PPO"),
    ("residual_ppo", "Residual-PPO"),
    ("gru_residual_ppo", "GRU-Res-PPO"),
    ("par_hwe", "PAR-HWE"),
]

RL_CURVES = [
    ("par_hwe", "PAR-HWE (Ours)", "#000000", "-", 1.45),
    ("gru_residual_ppo", "GRU-Res-PPO", "#003366", "--", 1.15),
    ("residual_ppo", "Residual-PPO", "#8B1A1A", "-.", 1.15),
    ("bc_ppo", "BC-PPO", "#555555", ":", 1.10),
    ("ppo_scratch", "PPO-Scratch", "#888888", (0, (3, 1, 1, 1)), 0.95),
]


def load_eval(method: str, tag: str) -> dict:
    return json.loads((RES_DIR / f"{method}_{tag}.json").read_text())


def main():
    print("=== RL_CAMPAIGN_S11 Verified Summary (seed=11, n=128 paired episodes, RTX 3090) ===")
    for m, label in METHODS:
        e1 = load_eval(m, "e1_calm")
        e2 = load_eval(m, "e2_kxmr_test")
        e5 = load_eval(m, "e5_cper")
        print(
            f"{label:13s} | E1 calm: {100*e1['ever_stable_2s']:5.1f}% (xy={e1['terminal_xy_m']:5.1f}m, tilt={e1['touch_tilt_deg']:5.1f}deg) | "
            f"E2 kxmr-test+d0.3: {100*e2['ever_stable_2s']:5.1f}% (xy={e2['terminal_xy_m']:5.1f}m, tilt={e2['touch_tilt_deg']:5.1f}deg, v={e2['touch_speed_mps']:5.2f}, fuel={e2['fuel_used_kg']:6.1f}kg) | "
            f"E5 cper: {100*e5['ever_stable_2s']:5.1f}% (tilt={e5['touch_tilt_deg']:5.1f}deg, v={e5['touch_speed_mps']:5.2f}, fuel={e5['fuel_used_kg']:6.1f}kg)"
        )

    # ---- Figure A: Learning Curves + E1/E2 Success + E5 CPER Touchdown Tilt ----
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.40), gridspec_kw={"width_ratios": [1.15, 1.05, 1.05]})

    # (a) Training Return Curves on kxmr-train+d0.3 (smoothed MA-5)
    ax = axes[0]
    for m, lbl, col, ls, lw in RL_CURVES:
        csv_p = RES_DIR / "runs" / f"{m}_s11" / "learning_curve.csv"
        xs, ys = [], []
        with csv_p.open() as f:
            for row in csv.DictReader(f):
                val = row.get("win_return", "")
                if val not in ("", "nan", "None"):
                    xs.append(float(row["transitions"]) / 1e6)
                    ys.append(float(val))
        xs, ys = np.array(xs), np.array(ys)
        if len(ys) >= 7:
            ys_s = np.convolve(ys, np.ones(7) / 7.0, mode="valid")
            xs_s = xs[6:]
        else:
            xs_s, ys_s = xs, ys
        ax.plot(xs_s, ys_s, color=col, ls=ls, lw=lw, label=lbl)
    ax.set_xlabel("Training Transitions (Millions)")
    ax.set_ylabel("Window Episode Return")
    ax.set_title("(a) Training on KXMR-train+d0.3")
    ax.set_xlim(0, 4.0)
    ax.grid(True, linestyle=":", color="#CCCCCC", lw=0.55)
    ax.legend(loc="lower right", borderpad=0.3, handlelength=1.8)

    # (b) E1 Calm vs E2 kxmr-test+d0.3 2s Settling Rate
    ax = axes[1]
    short_names = ["GNC\nv1", "GNC\nDOB", "PPO\nScr.", "BC\nPPO", "Res.\nPPO", "GRU\nRes.", "PAR\nHWE"]
    e1_sr = [100 * load_eval(m, "e1_calm")["ever_stable_2s"] for m, _ in METHODS]
    e2_sr = [100 * load_eval(m, "e2_kxmr_test")["ever_stable_2s"] for m, _ in METHODS]
    x = np.arange(len(METHODS))
    w = 0.38
    ax.bar(x - w/2, e1_sr, width=w, color="#003366", edgecolor="#000000", lw=0.55, label="E1 Calm")
    ax.bar(x + w/2, e2_sr, width=w, color="white", edgecolor="#8B1A1A", lw=0.65, hatch="///", label="E2 KXMR-test")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=6.4)
    ax.set_ylabel("2 s Settling Rate $S_{2\\mathrm{s}}$ (%)")
    ax.set_title("(b) E1 Calm vs. E2 KXMR-test")
    ax.set_ylim(0, 46)
    ax.grid(True, axis="y", linestyle=":", color="#CCCCCC", lw=0.55)
    ax.legend(loc="upper center", ncol=2, borderpad=0.25, columnspacing=0.8)

    # (c) Zero-Shot E5 CPER 20 Hz Touchdown Tilt (showing stability advantage of PAR-HWE!)
    ax = axes[2]
    focus = [
        ("zem_zev_v1_tuned", "GNC\nv1"),
        ("zem_zev_v1_dob", "GNC\nDOB"),
        ("residual_ppo", "Res.\nPPO"),
        ("gru_residual_ppo", "GRU\nRes."),
        ("par_hwe", "PAR\nHWE"),
    ]
    tilts = [load_eval(m, "e5_cper")["touch_tilt_deg"] for m, _ in focus]
    xf = np.arange(len(focus))
    cols = ["#DDDDDD", "#BBBBBB", "white", "#003366", "#000000"]
    hatches = ["", "", "///", "", ""]
    ecs = ["#000000", "#000000", "#8B1A1A", "#000000", "#000000"]
    for i in range(len(focus)):
        ax.bar(xf[i], tilts[i], width=0.58, color=cols[i], edgecolor=ecs[i], hatch=hatches[i], lw=0.7)
        ax.text(xf[i], tilts[i] + 0.6, f"{tilts[i]:.1f}°", ha="center", va="bottom", fontsize=6.6, color="#000000")
    ax.axhline(5.0, color="#000000", ls="--", lw=0.75)
    ax.text(4.35, 5.5, "5° gate", fontsize=6.1, ha="right", color="#000000")
    ax.set_xticks(xf)
    ax.set_xticklabels([f[1] for f in focus], fontsize=6.8)
    ax.set_ylabel("Touchdown Tilt Angle (deg)")
    ax.set_title("(c) E5 CPER 20 Hz Touchdown Tilt")
    ax.set_ylim(0, 27)
    ax.grid(True, axis="y", linestyle=":", color="#CCCCCC", lw=0.55)

    fig.tight_layout(w_pad=0.95)
    out1 = RES_DIR / "fig_s11_learning_and_comparison.pdf"
    fig.savefig(out1, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[saved] {out1}")

    # ---- Figure B: Real 40 Hz kxmr-test+d0.3 Trajectory Traces ----
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25))
    trace_specs = [
        ("zem_zev_v1_tuned", "ZEM/ZEV-v1", "#555555", ":"),
        ("zem_zev_v1_dob", "ZEM/ZEV-DOB", "#003366", "--"),
        ("residual_ppo", "Residual-PPO", "#8B1A1A", "-."),
        ("par_hwe", "PAR-HWE (Ours)", "#000000", "-"),
    ]
    for m, lbl, col, ls in trace_specs:
        tr = json.loads((RES_DIR / f"{m}_e2_kxmr_test.traj.json").read_text())
        p = np.asarray(tr["p"])
        v = np.asarray(tr["v"])
        tilt_deg = np.degrees(np.asarray(tr["tilt"]))
        h = p[:, 2] - 0.65
        # truncate strictly before first auto-reset jump (h jumps > 100 m)
        end = len(h)
        for idx in range(1, len(h)):
            if h[idx] - h[idx - 1] > 100.0:
                end = idx
                break
        t = np.arange(end) / 40.0
        r_xy = np.linalg.norm(p[:end, :2], axis=-1)
        axes[0].plot(r_xy, h[:end], color=col, ls=ls, lw=1.15, label=lbl)
        axes[1].plot(t, tilt_deg[:end], color=col, ls=ls, lw=1.10, label=lbl)
        axes[2].plot(-v[:end, 2], h[:end], color=col, ls=ls, lw=1.10, label=lbl)

    axes[0].axvline(26.0, color="#000000", ls=":", lw=0.75)
    axes[0].set_xlabel("Radial Distance $\\|p_{xy}\\|$ (m)")
    axes[0].set_ylabel("Altitude $h$ (m)")
    axes[0].set_title("(a) Descent Profile (kxmr-test+d0.3)")
    axes[0].set_ylim(0, 1200)
    axes[0].grid(True, linestyle=":", color="#CCCCCC", lw=0.55)
    axes[0].legend(loc="upper right", borderpad=0.3)

    axes[1].axhline(5.0, color="#000000", ls=":", lw=0.75)
    axes[1].set_xlabel("Flight Time $t$ (s)")
    axes[1].set_ylabel("Composite Tilt $\\vartheta$ (deg)")
    axes[1].set_title("(b) Attitude Tilt Evolution")
    axes[1].set_ylim(0, 35)
    axes[1].grid(True, linestyle=":", color="#CCCCCC", lw=0.55)

    axes[2].set_xlabel("Descent Speed $-v_z$ (m/s)")
    axes[2].set_ylabel("Altitude $h$ (m)")
    axes[2].set_title("(c) Vertical Braking Envelope")
    axes[2].set_ylim(0, 1200)
    axes[2].grid(True, linestyle=":", color="#CCCCCC", lw=0.55)

    fig.tight_layout(w_pad=1.0)
    out2 = RES_DIR / "fig_s11_trajectories_kxmr_test.pdf"
    fig.savefig(out2, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[saved] {out2}")


if __name__ == "__main__":
    main()
