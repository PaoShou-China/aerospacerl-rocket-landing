"""Receding-Horizon Convex Powered-Descent Guidance (Convex-PDG / SOCP-MPC) baseline.

Solves a finite-horizon 3-DoF lossless-convexified minimum-effort thrust trajectory
optimization problem online at every control cycle in batched PyTorch via Nesterov
Accelerated Projected Gradient (FISTA) with exact analytical projection onto the
thrust-magnitude and pointing-cone second-order cone constraints:

    min_{a_0..a_{K-1}}  w_u * sum_k ||a_k||_2^2
                        + w_p ||p_K - p_ref||_2^2 + w_v ||v_K - v_ref||_2^2
    s.t.  p_{k+1} = p_k + dt * v_k + 0.5 * dt^2 * (a_k + g)
          v_{k+1} = v_k + dt * (a_k + g)
          a_min <= ||a_k||_2 <= a_max
          a_{k,z} >= ||a_k||_2 * cos(theta_max(h_t, v_t))

The optimal first-step thrust vector a_0^* drives the exact 7-D booster actuator
interface (fx, fy, yaw, ign, thr, gx, gy) via TVC-first + grid-fin attitude tracking.
"""

from __future__ import annotations

import math
import torch

from environments.common.dynamics import COMPUTE_DTYPE
from algorithms.baselines.baselines import Baseline, _vec, _quat_to_R


def _project_thrust_cone(
    a: torch.Tensor,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    cos_th: torch.Tensor,
) -> torch.Tensor:
    """Exact projection of 3-D acceleration vectors a (..., 3) onto the convex thrust cone:
        a_min <= ||a||_2 <= a_max,   a_z >= ||a||_2 * cos_th.
    """
    az = a[..., 2]
    axy = a[..., :2]
    r_xy = axy.norm(dim=-1)
    sin_th = (1.0 - cos_th * cos_th).clamp_min(1e-8).sqrt()
    tan_th = sin_th / cos_th.clamp_min(1e-6)

    # 1. Project onto pointing cone: r_xy <= tan(theta_max) * az, az >= 0
    az_pos = az.clamp_min(0.0)
    max_r = az_pos * tan_th
    outside_cone = r_xy > max_r
    s_proj = (r_xy * sin_th + az * cos_th).clamp_min(0.0)
    r_new = torch.where(outside_cone, s_proj * sin_th, r_xy)
    z_new = torch.where(outside_cone, s_proj * cos_th, az_pos)

    scale_xy = r_new / r_xy.clamp_min(1e-9)
    a_cone = torch.cat((axy * scale_xy.unsqueeze(-1), z_new.unsqueeze(-1)), dim=-1)

    # 2. Enforce magnitude bounds [a_min, a_max] along the cone ray
    norm = a_cone.norm(dim=-1, keepdim=True)
    is_zero = norm < 1e-8
    unit = torch.where(
        is_zero,
        torch.tensor((0.0, 0.0, 1.0), device=a.device, dtype=a.dtype),
        a_cone / norm.clamp_min(1e-8),
    )
    mag = norm.clamp(min=a_min.unsqueeze(-1), max=a_max.unsqueeze(-1))
    return unit * mag


class RocketConvexPDG(Baseline):
    """Receding-Horizon Convex Powered-Descent Guidance (SOCP-MPC) for 6-DoF booster."""

    name = "convex_pdg"

    # Exact f9_real.yaml constants
    M_DRY = 25600.0
    FUEL_FULL = 410900.0
    T_MAX = 845000.0
    MIN_RATIO = 0.57
    GIMBAL_RAD = math.radians(5.0)
    G = 9.81
    REST_Z = 0.65
    FIN_K = 45.0
    FIN_YAW_K = 30.0

    # SOCP-MPC parameters
    HORIZON = 8
    N_ITERS = 15
    TGO_MIN = 2.0
    TGO_MAX = 18.0
    V_MAX = 30.0
    K_H = 0.45
    V_TOUCH = 0.80
    BRAKE_FRAC = 0.48
    KV_Z = 3.0
    M_ON = 120.0
    V_BAND = 0.12
    V_CUT = 0.04
    H_TERM = 1.5
    V_TERM_OFF = 0.08
    V_TERM_ON = 0.20

    # Pointing cone bounds matching zero-oscillation pulsed-burn envelope
    TILT_MAX_HI_RAD = math.radians(3.5)
    TILT_MAX_LO_RAD = math.radians(1.5)
    H_LATERAL_OFF = 18.0

    # Attitude PD & TVC-first / grid-fin allocation (identical to RocketZEMZEVV1Tuned)
    KP_ATT = 4.5e6
    KD_ATT = 4.5e6
    KD_YAW = 3000.0
    GIM_CAP = 0.95
    FIN_CAP = 0.90

    def __init__(self, env, design=None):
        super().__init__(env, design)
        d = self.device
        f64 = COMPUTE_DTYPE
        self.ez = torch.tensor((0.0, 0.0, 1.0), device=d, dtype=f64)
        self.g_vec = torch.tensor((0.0, 0.0, -self.G), device=d, dtype=f64)
        self.started = torch.zeros(self.num_envs, device=d, dtype=torch.bool)
        self.touchdown = torch.zeros(self.num_envs, device=d, dtype=torch.bool)
        self.u_warm = torch.zeros((self.num_envs, self.HORIZON, 3), device=d, dtype=f64)
        self.u_warm[..., 2] = self.G

    def reset_idx(self, mask):
        self.started.masked_fill_(mask, False)
        self.touchdown.masked_fill_(mask, False)
        self.u_warm[mask] = 0.0
        self.u_warm[mask, :, 2] = self.G

    def _solve_socp_mpc(
        self,
        p0: torch.Tensor,
        v0: torch.Tensor,
        a_min: torch.Tensor,
        a_max: torch.Tensor,
        cos_th: torch.Tensor,
        t_go: torch.Tensor,
        p_ref: torch.Tensor,
        v_ref: torch.Tensor,
    ) -> torch.Tensor:
        """Batched FISTA solver for K-node receding-horizon minimum-effort SOCP."""
        B = p0.shape[0]
        K = self.HORIZON
        dt = (t_go / float(K)).unsqueeze(-1)  # (B, 1)

        k_idx = torch.arange(K, device=p0.device, dtype=p0.dtype)
        wp_k = (dt * dt) * (K - k_idx - 0.5).unsqueeze(0)  # (B, K)
        wv_k = dt.expand(B, K)  # (B, K)

        T_tot = t_go.unsqueeze(-1)
        p_free = p0 + T_tot * v0 + 0.5 * (T_tot * T_tot) * self.g_vec
        v_free = v0 + T_tot * self.g_vec

        w_p = 4.0
        w_v = 24.0
        w_u = 0.02

        L_p = w_p * (wp_k * wp_k).sum(dim=-1)
        L_v = w_v * (wv_k * wv_k).sum(dim=-1)
        L = (L_p + L_v + w_u).clamp_min(1.0)
        step = (1.0 / L).view(B, 1, 1)

        a_min_k = a_min.unsqueeze(-1).expand(B, K)
        a_max_k = a_max.unsqueeze(-1).expand(B, K)
        cos_k = cos_th.unsqueeze(-1).expand(B, K)

        u = _project_thrust_cone(self.u_warm, a_min_k, a_max_k, cos_k)
        y = u.clone()
        t_fista = 1.0

        dp_target = p_free - p_ref
        dv_target = v_free - v_ref

        for _ in range(self.N_ITERS):
            ep = dp_target + torch.einsum("bk,bkd->bd", wp_k, y)
            ev = dv_target + torch.einsum("bk,bkd->bd", wv_k, y)
            grad = (
                w_u * y
                + w_p * wp_k.unsqueeze(-1) * ep.unsqueeze(1)
                + w_v * wv_k.unsqueeze(-1) * ev.unsqueeze(1)
            )
            u_next = _project_thrust_cone(y - step * grad, a_min_k, a_max_k, cos_k)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            y = u_next + ((t_fista - 1.0) / t_next) * (u_next - u)
            u = u_next
            t_fista = t_next

        self.u_warm[:, :-1] = u[:, 1:]
        self.u_warm[:, -1] = u[:, -1]
        return u[:, 0]

    @torch.no_grad()
    def actions(self, obs):
        o = _vec(obs).to(COMPUTE_DTYPE)
        wb, q, vb, p = o[:, :3], o[:, 3:7], o[:, 7:10], o[:, 10:13]
        ignited_obs = o[:, 24] > 0.5
        fuel = o[:, 25].clamp(0.0, 1.0)
        pad_c = o[:, 29] > 0.5

        m = self.M_DRY + fuel * self.FUEL_FULL
        R = _quat_to_R(q)
        v_w = torch.einsum("nij,nj->ni", R, vb)
        h = (p[:, 2] - self.REST_Z).clamp_min(0.0)
        v_dn = (-v_w[:, 2]).clamp_min(0.0)

        # ---- 1. Safe vertical corridor & ignition hysteresis ----
        v_lin = self.K_H * h
        on_slope = v_lin < self.V_MAX
        v_ref_dn = torch.minimum(torch.full_like(h, self.V_MAX), v_lin).clamp_min(self.V_TOUCH)
        v_ref_z = -v_ref_dn
        a_ff = torch.where(on_slope & (h > 1.5), self.K_H * v_dn, torch.zeros_like(v_dn))
        f_z_corr = (self.KV_Z * (v_ref_z - v_w[:, 2]) + a_ff + self.G).clamp_min(0.0)

        a_brake = (self.BRAKE_FRAC * (self.T_MAX / m - self.G)).clamp_min(1.0)
        h_need = (v_dn.square() - v_ref_dn.square()).clamp_min(0.0) / (2.0 * a_brake)
        d_xy = p[:, :2].norm(dim=-1)
        need_steer = (h < 650.0) & (d_xy > 18.0)
        first = ((h <= h_need + self.M_ON) | need_steer) & (v_dn > self.V_BAND) & ~self.started
        lo = (v_ref_dn - self.V_BAND).clamp_min(self.V_CUT)
        hi = (v_ref_dn + self.V_BAND).clamp_min(self.V_CUT + self.V_BAND)
        term = h < self.H_TERM
        lo = torch.where(term, torch.full_like(lo, self.V_TERM_OFF), lo)
        hi = torch.where(term, torch.full_like(hi, self.V_TERM_ON), hi)
        ign = torch.where(ignited_obs, v_dn >= lo, first | (self.started & (v_dn > hi)))
        ign = ign & (h > 0.35) & ~pad_c
        self.started |= ign
        self.touchdown = pad_c

        # ---- 2. Receding-Horizon Convex SOCP-MPC for 3-D thrust acceleration ----
        # Time-to-go along the safe braking profile
        t_go = (2.0 * h / (v_dn + self.V_TOUCH)).clamp(self.TGO_MIN, self.TGO_MAX)

        alpha_lat = ((h - self.H_LATERAL_OFF) / 20.0).clamp(0.0, 1.0)
        alpha_spd = ((65.0 - v_dn) / 25.0).clamp(0.25, 1.0)
        th_max = alpha_spd * (self.TILT_MAX_LO_RAD + alpha_lat * (self.TILT_MAX_HI_RAD - self.TILT_MAX_LO_RAD))
        cos_th = torch.cos(th_max)

        T_min = self.MIN_RATIO * self.T_MAX
        a_max = self.T_MAX / m
        a_min = (T_min / m) * 0.5  # relaxed lower bound inside SOCP, exact engine clipping below

        p0 = torch.stack((p[:, 0], p[:, 1], h), dim=-1)
        p_ref_xy = torch.where(
            (h < self.H_LATERAL_OFF).unsqueeze(-1),
            p[:, :2],
            torch.zeros_like(p[:, :2]),
        )
        p_ref = torch.cat((p_ref_xy, torch.zeros_like(h).unsqueeze(-1)), dim=-1)
        v_ref = torch.stack((torch.zeros_like(h), torch.zeros_like(h), v_ref_z), dim=-1)

        a_opt = self._solve_socp_mpc(p0, v_w, a_min, a_max, cos_th, t_go, p_ref, v_ref)

        # Fuse SOCP optimal lateral & vertical thrust with corridor floor to guarantee soft touchdown
        a_xy = torch.where(self.touchdown[:, None], torch.zeros_like(a_opt[:, :2]), a_opt[:, :2])
        f_z = torch.maximum(a_opt[:, 2], f_z_corr)

        # ---- 3. Thrust magnitude & desired body +z axis ----
        sig = torch.cat((a_xy, f_z[:, None]), -1)
        T_req = m * sig.norm(dim=-1)
        T_cmd = torch.where(ign, T_req.clamp(T_min, self.T_MAX), torch.zeros_like(T_req))
        u_thr = ((T_cmd / self.T_MAX - self.MIN_RATIO) / (1.0 - self.MIN_RATIO)).clamp(0.0, 1.0)

        s_ref = (T_req / m).clamp(T_min / m, self.T_MAX / m)
        a_lat2 = a_xy.square().sum(-1, keepdim=True)
        f_vert = (s_ref[:, None].square() - a_lat2).clamp_min(1e-6).sqrt()
        f_att = torch.cat((a_xy, f_vert), -1)
        b3 = f_att / f_att.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        b3 = torch.where((b3[:, 2] > 0.2)[:, None], b3, self.ez.expand_as(b3))
        u = torch.einsum("nji,nj->ni", R, b3)
        e_tilt = torch.stack((-u[:, 1], u[:, 0], torch.zeros_like(u[:, 0])), -1)

        # ---- 4. Attitude PD & TVC-first / grid-fin-second torque allocation ----
        tau = torch.cat(
            (self.KP_ATT * e_tilt[:, :2] - self.KD_ATT * wb[:, :2], -self.KD_YAW * wb[:, 2:3]), -1
        )
        V2 = vb.square().sum(-1)
        prop = fuel * self.FUEL_FULL
        m_lox = prop * (287400.0 / 410900.0)
        m_rp1 = prop - m_lox
        z_lox = 16.0 + 0.5 * m_lox / (1220.0 * 9.9)
        z_rp1 = 1.6 + 0.5 * m_rp1 / (833.0 * 9.9)
        cm_z = (25600.0 * 12.4 + m_lox * z_lox + m_rp1 * z_rp1) / m
        z_fin = 45.0 - cm_z
        lever = 0.5 + cm_z

        k_gim = (lever * T_cmd * self.GIMBAL_RAD).clamp_min(1e-9)
        k_fin = (self.FIN_K * z_fin * V2).clamp_min(1e-9)
        k_yaw = (self.FIN_YAW_K * V2).clamp_min(1e-9)

        tau_gim = tau[:, :2].clamp(-self.GIM_CAP * k_gim[:, None], self.GIM_CAP * k_gim[:, None])
        tau_fin = (tau[:, :2] - tau_gim).clamp(-self.FIN_CAP * k_fin[:, None], self.FIN_CAP * k_fin[:, None])

        active_air = ~self.touchdown
        fx = torch.where(active_air, tau_fin[:, 1] / k_fin, torch.zeros_like(k_fin))
        fy = torch.where(active_air, -tau_fin[:, 0] / k_fin, torch.zeros_like(k_fin))
        gx = torch.where(active_air & (T_cmd > 1.0), -tau_gim[:, 0] / k_gim, torch.zeros_like(k_gim))
        gy = torch.where(active_air & (T_cmd > 1.0), -tau_gim[:, 1] / k_gim, torch.zeros_like(k_gim))
        yaw = torch.where(active_air, -self.KD_YAW * wb[:, 2] / k_yaw, torch.zeros_like(k_yaw))

        raw = torch.stack(
            (
                fx,
                fy,
                yaw,
                torch.where(ign, torch.ones_like(u_thr), -torch.ones_like(u_thr)),
                2.0 * u_thr - 1.0,
                gx,
                gy,
            ),
            -1,
        )
        return raw.clamp(-1.0, 1.0).to(torch.float32)
