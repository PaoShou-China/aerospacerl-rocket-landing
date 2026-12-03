"""Generate austere, classic IEEE TAES (8-9 pt) wireframe placeholder figures within <=9.5 page budget.

Upgraded high-impact scientific layout:
  - Fig. 4 (two-column, 3 panels): Monte Carlo Landing Dispersion (px, py) + Touchdown Safety Phase
    (||v_td|| vs. tilt) + 2 s Continuous Settling Zoom.
  - Fig. 5 (two-column, 3 panels): 5-Seed Learning Curves + E4 Gust/Shear Stress Sweep +
    E5 Zero-Shot 8-Date CPER Transfer.
  - Fig. 7 (single-column, 1 panel): Implicit Wind-Wrench Linear-Probe Reconstruction (Proposition 2).
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#000000",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUT_DIR = Path(__file__).resolve().parents[2] / "manuscript" / "images" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _decorate(ax, title: str, xlabel: str, ylabel: str, badge: str, note: str) -> None:
    ax.set_facecolor("white")
    ax.set_title(title, color="#000000", pad=5)
    ax.set_xlabel(xlabel, color="#000000")
    ax.set_ylabel(ylabel, color="#000000")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["", "", "", "", ""])
    ax.set_yticklabels(["", "", "", "", ""])
    ax.grid(True, linestyle=":", linewidth=0.55, color="#CCCCCC")

    box = Rectangle(
        (0.06, 0.28), 0.88, 0.44,
        facecolor="white", edgecolor="#333333", linewidth=0.75, linestyle="--",
        transform=ax.transAxes, zorder=4,
    )
    ax.add_patch(box)
    ax.text(
        0.50, 0.58, badge,
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#000000",
        transform=ax.transAxes, zorder=5,
    )
    ax.text(
        0.50, 0.40, note,
        ha="center", va="center", fontsize=7.6, color="#333333",
        transform=ax.transAxes, zorder=5,
    )


def make_fig4_dispersion_and_settling() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.20, top=0.84, wspace=0.28)

    _decorate(
        axes[0],
        "(a) Monte Carlo Dispersion",
        "Crossrange $p_x$ (m)",
        "Downrange $p_y$ (m)",
        "[TBD: N=256 Scatter]",
        "$R_{\\mathrm{pad}}=26$ m & $3\\sigma$ ellipses\nConvex-PDG vs. AeroGate",
    )
    _decorate(
        axes[1],
        "(b) Touchdown Safety Phase",
        "Touchdown Tilt $\\vartheta_{\\mathrm{td}}$ (deg)",
        "Touch Speed $\\|v_{\\mathrm{td}}\\|$ (m/s)",
        "[TBD: Safety Envelope]",
        "Fatal ($15^\\circ$, 6 m/s) vs.\n2 s settling ($5^\\circ$) gates",
    )
    _decorate(
        axes[2],
        "(c) 2 s Settling Zoom",
        "Time $t - t_{\\mathrm{td}}$ (s)",
        "Tilt $\\vartheta$ ($^\\circ$) / $\\|v\\|$",
        "[TBD: Settling Window]",
        "81-step continuity\nPad cutoff $\\Lambda \\equiv 0$",
    )

    out = OUT_DIR / "fig5_placeholder_e2_traj.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[saved] {out}")


def make_fig5_learning_robustness_ood() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.20, top=0.84, wspace=0.28)

    _decorate(
        axes[0],
        "(a) 5-Seed Learning Curves",
        "Transitions (Millions)",
        "Dev Settling $S_{2\\mathrm{s}}$ (%)",
        "[TBD: Sample Efficiency]",
        "5-seed mean $\\pm$ std\n5 RL baselines vs. Ours",
    )
    _decorate(
        axes[1],
        "(b) Gust & Shear Sweep",
        "Gust Severity / Shear $Q_1$--$Q_4$",
        "Settling Rate $S_{2\\mathrm{s}}$ (%)",
        "[TBD: Failure Boundary]",
        "Saturation collapse knee\n(Proposition 3)",
    )
    _decorate(
        axes[2],
        "(c) Zero-Shot CPER (8 Dates)",
        "Held-Out CPER Date",
        "Settling Rate $S_{2\\mathrm{s}}$ (%)",
        "[TBD: 20 Hz OOD]",
        "8 Colorado sonic dates\nPaired Wilcoxon tests",
    )

    out = OUT_DIR / "fig6_placeholder_e4_e5.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[saved] {out}")


def make_fig7_wind_probe() -> None:
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.05))
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.22, top=0.85)

    _decorate(
        ax,
        "Implicit Wind-Wrench Linear Probe",
        "Descent Time $t$ (s)",
        "Crosswind $v_w$ (m/s)",
        "[TBD: Wind Reconstruction $R^2$]",
        "True $v_w(t)$ vs. ridge probe from $z_t^{\\mathrm{wind}}$\nAeroGate vs. w/o Action History (Prop. 2)",
    )

    out = OUT_DIR / "fig7_placeholder_wind_probe.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[saved] {out}")


if __name__ == "__main__":
    make_fig4_dispersion_and_settling()
    make_fig5_learning_robustness_ood()
    make_fig7_wind_probe()
