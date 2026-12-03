"""Generate Fig. 2: Classic technical-drafting / JGCD free-body diagram of 6-DoF booster.

Austere old-school aerospace engineering style:
  - Crisp black linework for vehicle geometry, hatched ground plane, thin dimension lines.
  - Restrained ink hierarchy: black for kinematics/frames, classic navy (#003366) for body axes,
    muted crimson (#8B1A1A) for thrust/drag force vectors.
"""

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch, Arc
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taes_style import apply_taes_style, COLORS, SINGLE_COL_W, save_fig

apply_taes_style()

PROJ_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = PROJ_ROOT / "manuscript" / "images" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_BLK  = COLORS["text"]
C_DARK = COLORS["classical"]
C_NAVY = COLORS["proposed"]
C_CRIM = COLORS["constraint"]
C_GRID = COLORS["grid"]
C_FILL = COLORS["panel_bg"]


def make_fig_geometry():
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W, 2.65))
    ax.set_xlim(-24.0, 29.5)
    ax.set_ylim(-5.0, 41.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Ground line & hatched landing pad (classic mechanical-engineering drafting)
    ax.plot([-22, 27], [0, 0], color=C_BLK, lw=0.9)
    pad = Rectangle((-11, -1.4), 22, 1.4, facecolor=C_GRID, edgecolor=C_BLK,
                    hatch="////", lw=0.85)
    ax.add_patch(pad)
    ax.text(0, -3.7, r"Landing Pad ($R_{\mathrm{pad}}=26$ m)",
            ha="center", va="center", fontsize=8.5, color=C_BLK)

    def arr(x1, y1, x2, y2, col=C_BLK, lw=0.95, ls="-"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=3.8,head_width=2.1",
                            color=col, lw=lw, linestyle=ls, zorder=6)
        ax.add_patch(a)

    # World ENU frame
    arr(-19.0, 0, -19.0, 8.5, C_BLK, 0.9)
    arr(-19.0, 0, -11.0, 0, C_BLK, 0.9)
    ax.text(-20.0, 8.5, r"$z_W$", fontsize=8.8, color=C_BLK, ha="right")
    ax.text(-10.5, 1.1, r"$x_W$", fontsize=8.8, color=C_BLK, ha="left")

    theta = np.radians(15.0)
    c, s = np.cos(theta), np.sin(theta)
    bx_hat = np.array([c, -s])
    bz_hat = np.array([s, c])

    base = np.array([0.5, 9.5])
    L_body = 26.0
    W_half = 1.6

    def to_w(x_b, z_b):
        return base + x_b * bx_hat + z_b * bz_hat

    # Booster fuselage (white technical drawing with crisp outline)
    corners = np.array([to_w(-W_half, 0), to_w(W_half, 0), to_w(W_half, L_body), to_w(-W_half, L_body)])
    ax.add_patch(Polygon(corners, closed=True, facecolor=COLORS["bg"], edgecolor=C_BLK, lw=1.05, zorder=3))

    # Interstage (subtle panel tint)
    inter = np.array([to_w(-W_half, L_body - 4.0), to_w(W_half, L_body - 4.0), to_w(W_half, L_body), to_w(-W_half, L_body)])
    ax.add_patch(Polygon(inter, closed=True, facecolor=C_GRID, edgecolor=C_BLK, lw=0.75, zorder=3))

    # Dual-tank bulkhead division line (engineering detail)
    b1, b2 = to_w(-W_half, 10.5), to_w(W_half, 10.5)
    ax.plot([b1[0], b2[0]], [b1[1], b2[1]], color=C_DARK, lw=0.6, ls="--", zorder=4)

    # Grid fins (cross-hatched)
    for side in (-1, 1):
        fin = np.array([
            to_w(side * W_half, 22.8), to_w(side * (W_half + 2.4), 22.8),
            to_w(side * (W_half + 2.4), 24.4), to_w(side * W_half, 24.4),
        ])
        ax.add_patch(Polygon(fin, closed=True, facecolor=C_FILL, edgecolor=C_BLK,
                             hatch="xxx", lw=0.75, zorder=4))

    # Landing legs (clean truss lines)
    for side in (-1, 1):
        p1 = to_w(side * W_half, 4.5)
        p2 = to_w(side * (W_half + 3.8), -1.8)
        p3 = to_w(side * W_half, 0.2)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_BLK, lw=1.1, zorder=4)
        ax.plot([p3[0], p2[0]], [p3[1], p2[1]], color=C_DARK, lw=0.75, zorder=4)

    # Engine nozzle & TVC thrust vector (clean dashed line-of-action)
    noz = np.array([to_w(-0.9, 0), to_w(0.9, 0), to_w(1.2, -1.8), to_w(-1.2, -1.8)])
    ax.add_patch(Polygon(noz, closed=True, facecolor=C_DARK, edgecolor=C_BLK, lw=0.75, zorder=4))
    tvc_ang = theta + np.radians(10.0)
    t_start = to_w(0, -1.8)
    t_end = t_start + 7.5 * np.array([np.sin(tvc_ang), np.cos(tvc_ang)])
    arr(t_start[0], t_start[1], t_end[0], t_end[1], C_CRIM, 1.35)
    p_end = t_start - 4.2 * np.array([np.sin(tvc_ang), np.cos(tvc_ang)])
    ax.plot([t_start[0], p_end[0]], [t_start[1], p_end[1]], color=C_DARK, lw=0.75, ls="--", zorder=2)
    ax.text(t_end[0] + 2.2, t_end[1] - 1.8, r"$F_{\mathrm{TVC}}$ ($\delta_g$)",
            fontsize=8.5, color=C_CRIM, ha="left")

    # Center of mass + gravity
    cm = to_w(0, 9.5)
    ax.plot(cm[0], cm[1], marker="o", ms=4.2, color=C_BLK, zorder=7)
    arr(cm[0], cm[1], cm[0], cm[1] - 6.8, C_BLK, 0.95)
    ax.text(cm[0] - 3.8, cm[1] - 5.2, r"$m(t)g$", fontsize=8.5, color=C_BLK, ha="right", va="center")

    # Body axes from CM
    bz_tip = cm + 8.5 * bz_hat
    bx_tip = cm + 7.2 * bx_hat
    arr(cm[0], cm[1], bz_tip[0], bz_tip[1], C_NAVY, 1.05)
    arr(cm[0], cm[1], bx_tip[0], bx_tip[1], C_NAVY, 1.05)
    ax.text(bz_tip[0] + 2.4, bz_tip[1] + 0.6, r"$z_b$", fontsize=8.8, color=C_NAVY, ha="left", va="center")
    ax.text(bx_tip[0] + 0.9, bx_tip[1] - 0.3, r"$x_b$", fontsize=8.8, color=C_NAVY, ha="left", va="center")

    # CM callout
    ax.text(cm[0] + 6.8, cm[1] + 2.3, r"CM $z_{\mathrm{cm}}(m)$", fontsize=8.5, color=C_BLK, ha="left")
    ax.plot([cm[0] + 0.5, cm[0] + 6.4], [cm[1] + 0.3, cm[1] + 2.1], color=C_BLK, lw=0.6, ls=":")

    # Vertical reference + tilt angle arc
    ax.plot([cm[0], cm[0]], [cm[1], cm[1] + 9.2], color=C_DARK, ls=":", lw=0.8)
    arc = Arc((cm[0], cm[1]), 11.5, 11.5, angle=0, theta1=75, theta2=90, color=C_BLK, lw=0.85)
    ax.add_patch(arc)
    ax.text(cm[0] + 1.15, cm[1] + 7.5, r"$\vartheta$", fontsize=8.8, color=C_BLK, ha="center")

    # Unmeasured wind velocity profile arrows
    for yw in (32.5, 26.0, 19.5):
        arr(-21.0, yw, -10.5, yw, C_DARK, 1.0, ls="--")
    ax.text(-15.8, 34.4, r"Unmeasured Wind" + "\n" + r"$v_w(z,t)$",
            fontsize=8.5, color=C_BLK, ha="center", va="bottom")

    # Grid-fin aerodynamic wrench
    fin_pt = to_w(0, 23.6)
    arr(fin_pt[0], fin_pt[1], fin_pt[0] + 8.5, fin_pt[1] - 1.2, C_CRIM, 1.1)
    ax.text(fin_pt[0] + 8.8, fin_pt[1] - 1.2, r"$F_{\mathrm{fin}}, \tau_{\mathrm{fin}}$",
            fontsize=8.5, color=C_CRIM, ha="left", va="center")

    # Lateral body drag
    drag_pt = to_w(0, 14.5)
    arr(drag_pt[0] - 8.5, drag_pt[1], drag_pt[0] - 1.8, drag_pt[1], C_CRIM, 1.1)
    ax.text(drag_pt[0] - 9.0, drag_pt[1] - 1.6, r"$F_{\mathrm{drag}}$",
            fontsize=8.5, color=C_CRIM, ha="right", va="center")

    # Altitude dimension line
    ax.plot([base[0] - 7.0, base[0] - 7.0], [0.2, base[1]], color=C_BLK, ls="--", lw=0.7)
    ax.plot([base[0] - 7.8, base[0] - 6.2], [base[1], base[1]], color=C_BLK, lw=0.7)
    ax.text(base[0] - 8.0, base[1] / 2, r"$h$", fontsize=8.8, color=C_BLK, ha="right", va="center")

    out = FIG_DIR / "fig_geometry.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"[saved] {out}")


if __name__ == "__main__":
    make_fig_geometry()
