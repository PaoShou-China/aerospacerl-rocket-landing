"""Summarize and plot real remote RTX 3090 PHASE0_V4 results in classic IEEE scholarly style."""
from __future__ import annotations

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
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "legend.fontsize": 6.8,
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "#000000",
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#000000",
    "pdf.fonttype": 42,
})

RES_DIR = Path(__file__).resolve().parents[1] / "results" / "PHASE0_V4"

def main():
    rows = []
    for p in sorted(RES_DIR.glob("*.json")):
        if p.name.endswith(".traj.json"):
            continue
        r = json.loads(p.read_text())
        xys = np.array(r["per_ep_xy"])
        n_pad = int((xys <= 26.0).sum())
        rows.append((r, n_pad))
        print(
            f"{r['method']:17s} | {r['wind']:9s} d={r['dryden']} | "
            f"succ={100*r['ever_stable_2s']:5.1f}% pad={100*r['pad_touch_rate']:5.1f}% "
            f"term={100*r['terminated_rate']:5.1f}% | "
            f"xy_mean={r['terminal_xy_m']:5.1f}m xy_med={r['terminal_xy_median_m']:5.1f}m "
            f"(<=26m: {n_pad}/64) | tilt={r['touch_tilt_deg']:4.1f}deg v={r['touch_speed_mps']:5.2f} | "
            f"fuel={r['fuel_used_kg']:6.1f}kg | gsat={100*r['gimbal_sat_rate']:4.1f}% "
            f"fsat={100*r['fin_sat_rate']:4.1f}%"
        )

    # Build classic 3-panel IEEE diagnostic figure
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35))
    conds = [("calm", 0.0, "Calm"), ("kxmr-dev", 0.3, "KXMR-dev\n+d0.3"), ("kxmr-test", 0.3, "KXMR-test\n+d0.3")]
    by_key = {(r["method"], r["wind"], r["dryden"]): r for r, _ in rows}

    x = np.arange(len(conds))
    w = 0.35

    # (a) 2s Settling Success Rate & Pad-Touch Rate
    ax = axes[0]
    t_succ = [100 * by_key[("zem_zev_v1_tuned", wn, dr)]["ever_stable_2s"] for wn, dr, _ in conds]
    d_succ = [100 * by_key[("zem_zev_v1_dob", wn, dr)]["ever_stable_2s"] for wn, dr, _ in conds]
    ax.bar(x - w/2, t_succ, width=w, color="#003366", edgecolor="#000000", lw=0.6, label="ZEM/ZEV-v1")
    ax.bar(x + w/2, d_succ, width=w, color="white", edgecolor="#000000", lw=0.65, hatch="///", label="ZEM/ZEV-DOB")
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in conds], fontsize=7.0)
    ax.set_ylabel("2 s Settling Rate $S_{2\\mathrm{s}}$ (%)")
    ax.set_title("(a) 2 s Settling Rate (n=64)")
    ax.set_ylim(0, 26)
    ax.grid(True, axis="y", linestyle=":", color="#CCCCCC", lw=0.55)
    ax.legend(loc="upper right", borderpad=0.3)

    # (b) Touchdown Tilt Angle (showing DOB wind-torque attenuation!)
    ax = axes[1]
    t_tilt = [by_key[("zem_zev_v1_tuned", wn, dr)]["touch_tilt_deg"] for wn, dr, _ in conds]
    d_tilt = [by_key[("zem_zev_v1_dob", wn, dr)]["touch_tilt_deg"] for wn, dr, _ in conds]
    ax.bar(x - w/2, t_tilt, width=w, color="#003366", edgecolor="#000000", lw=0.6, label="ZEM/ZEV-v1")
    ax.bar(x + w/2, d_tilt, width=w, color="white", edgecolor="#8B1A1A", lw=0.7, hatch="///", label="ZEM/ZEV-DOB")
    ax.axhline(5.0, color="#000000", ls="--", lw=0.75)
    ax.text(2.42, 5.6, "5 deg limit", fontsize=6.2, ha="right", color="#000000")
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in conds], fontsize=7.0)
    ax.set_ylabel("Touchdown Tilt (deg)")
    ax.set_title("(b) Attitude Tilt Attenuation")
    ax.set_ylim(0, 32)
    ax.grid(True, axis="y", linestyle=":", color="#CCCCCC", lw=0.55)
    ax.legend(loc="upper left", borderpad=0.3)

    # (c) Representative kxmr-test+d0.3 horizontal trajectory (altitude vs radial distance)
    ax = axes[2]
    for m, col, ls, lbl in [
        ("zem_zev_v1_tuned", "#003366", "-", "ZEM/ZEV-v1"),
        ("zem_zev_v1_dob", "#8B1A1A", "--", "ZEM/ZEV-DOB"),
    ]:
        tp = RES_DIR / f"{m}_kxmr-test_d0.3_s101.traj.json"
        tr = json.loads(tp.read_text())
        if isinstance(tr, dict) and "p" in tr:
            pts = np.asarray(tr["p"])
            r_xy = np.linalg.norm(pts[:, :2], axis=-1)
            h = pts[:, 2] - 0.65
            ax.plot(r_xy, h, color=col, ls=ls, lw=1.15, label=lbl)
    ax.axvline(26.0, color="#000000", ls=":", lw=0.8)
    ax.text(28.0, 900, "26 m pad", fontsize=6.2, color="#000000")
    ax.set_xlabel("Radial Distance $\\|p_{xy}\\|$ (m)")
    ax.set_ylabel("Altitude $h$ (m)")
    ax.set_title("(c) kxmr-test+d0.3 Trace")
    ax.set_ylim(0, 1400)
    ax.grid(True, linestyle=":", color="#CCCCCC", lw=0.55)
    ax.legend(loc="upper right", borderpad=0.3)

    fig.tight_layout(w_pad=1.0)
    out = RES_DIR / "phase0_v4_diagnostics.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
