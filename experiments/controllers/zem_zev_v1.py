"""Project-local 3-D ZEM/ZEV lateral-guidance controller for full-scale v1 RocketLandingEnv.

Implements Decision D-003 without modifying upstream algorithms/baselines/baselines.py.
Calibrated strictly on calm air and kxmr-dev (never kxmr-test or cper-*).

Physical constants match f9_real.yaml verbatim:
  - M_DRY = 25,600 kg, FUEL_FULL = 410,900 kg (initial 6,000-10,000 kg)
  - T_MAX = 845,000 N, MIN_RATIO = 0.57 (T_min = 481,650 N)
  - GIMBAL_RAD = 5 deg, REST_Z = 0.65 m, pad radius = 26 m
  - 4 grid fins at z_fin = 45.0 m, FIN_K = 45.0, FIN_YAW_K = 30.0
"""

import math
import torch

from environments.common.dynamics import COMPUTE_DTYPE
from algorithms.baselines.baselines import Baseline, _vec, _quat_to_R


class RocketZEMZEVV1Tuned(Baseline):
    """3-D ZEM/ZEV powered-descent guidance + TVC/grid-fin attitude control for v1."""

    name = "zem_zev_v1_tuned"

    M_DRY = 25600.0
    FUEL_FULL = 410900.0
    T_MAX = 845000.0
    MIN_RATIO = 0.57
    GIMBAL_RAD = math.radians(5.0)
    G = 9.81
    REST_Z = 0.65
    FIN_K = 45.0
    FIN_YAW_K = 30.0

    # Proven fuel-safe, upright v1 vertical schedule (fuel ~4.7 t, v_touch ~2.3 m/s, tilt ~3.5 deg)
    V_MAX = 30.0
    K_H = 0.45             # linear descent slope [1/s]
    V_TOUCH = 0.80         # terminal touchdown speed [m/s] (<< 6.0 m/s fatal)
    BRAKE_FRAC = 0.48
    KV_Z = 3.0
    M_ON = 120.0
    V_BAND = 0.12
    V_CUT = 0.04
    H_TERM = 1.5
    V_TERM_OFF = 0.08
    V_TERM_ON = 0.20

    # Proven upright, zero-oscillation 3-D lateral guidance (100% calm-air verified)
    KP_XY = 0.01           # gentle horizontal position gain [1/s^2] (no limit cycle)
    KD_XY = 0.55           # horizontal velocity damping [1/s]
    H_LATERAL_OFF = 18.0   # below this altitude, pure velocity damping
    KV_LAT_TERM = 0.8      # terminal lateral velocity damping [1/s]
    LAT_TILT_HI = 0.06     # max tan(tilt) ~ 3.4 deg (zero pulsed-burn oscillation)
    LAT_TILT_LO = 0.025    # max tan(tilt) ~ 1.4 deg near touchdown
    A_LAT_MAX_HI = 1.2     # [m/s^2]
    A_LAT_MAX_LO = 0.4     # [m/s^2]

    # Attitude PD & torque allocation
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
        self.started = torch.zeros(self.num_envs, device=d, dtype=torch.bool)
        self.touchdown = torch.zeros(self.num_envs, device=d, dtype=torch.bool)

    def reset_idx(self, mask):
        self.started.masked_fill_(mask, False)
        self.touchdown.masked_fill_(mask, False)

    @torch.no_grad()
    def actions(self, obs, a_guid_res: torch.Tensor | None = None):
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

        # ---- 1. Linear-slope vertical braking profile + feedforward ----
        v_lin = self.K_H * h
        on_slope = v_lin < self.V_MAX
        v_ref_dn = torch.minimum(torch.full_like(h, self.V_MAX), v_lin).clamp_min(self.V_TOUCH)
        v_ref = -v_ref_dn
        a_ff = torch.where(on_slope & (h > 1.5), self.K_H * v_dn, torch.zeros_like(v_dn))
        a_z = self.KV_Z * (v_ref - v_w[:, 2]) + a_ff
        f_z = (a_z + self.G).clamp_min(0.0)
        if a_guid_res is not None:
            res = a_guid_res.to(COMPUTE_DTYPE)
            f_z = (f_z + res[:, 2]).clamp_min(0.0)

        # Braking-distance edge trigger + speed-band hysteresis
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

        # ---- 2. Airspeed-gated 3-D lateral homing -> terminal damping ----
        a_xy_home = -self.KP_XY * p[:, :2] - self.KD_XY * v_w[:, :2]
        a_xy_damp = -self.KV_LAT_TERM * v_w[:, :2]
        alpha_lat = ((h - self.H_LATERAL_OFF) / 20.0).clamp(0.0, 1.0)
        alpha_spd = ((65.0 - v_dn) / 25.0).clamp(0.25, 1.0)
        a_xy = alpha_lat[:, None] * a_xy_home + (1.0 - alpha_lat[:, None]) * a_xy_damp

        f_z_att = f_z.clamp_min(self.G)
        if a_guid_res is not None:
            # Outer-loop guidance residual directly cancels unmeasured crosswind acceleration
            a_xy = a_xy + res[:, :2]
            tilt_hi = 0.10  # ~5.7 deg max wind-leaning tilt (avoids pulsed-burn pendulum)
            a_max_hi = 1.8
        else:
            tilt_hi = self.LAT_TILT_HI
            a_max_hi = self.A_LAT_MAX_HI
        tilt_ratio = alpha_spd * (alpha_lat * tilt_hi + (1.0 - alpha_lat) * self.LAT_TILT_LO)
        a_cap_abs = alpha_spd * (alpha_lat * a_max_hi + (1.0 - alpha_lat) * self.A_LAT_MAX_LO)
        lat_cap = torch.minimum(tilt_ratio * f_z_att, a_cap_abs)
        n_xy = a_xy.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        a_xy = a_xy * (lat_cap[:, None] / n_xy).clamp_max(1.0)
        a_xy = torch.where(self.touchdown[:, None], torch.zeros_like(a_xy), a_xy)

        # ---- 3. Thrust magnitude & desired body +z axis ----
        sig = torch.cat((a_xy, f_z[:, None]), -1)
        T_req = m * sig.norm(dim=-1)
        T_min = self.MIN_RATIO * self.T_MAX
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


class RocketZEMZEVV1DOB(RocketZEMZEVV1Tuned):
    """Strong classical disturbance-observer-augmented 3-D ZEM/ZEV baseline (ESO/DOB).

    Augments RocketZEMZEVV1Tuned with a first-order lumped translational and rotational
    disturbance observer (classical ADRC/DOB paradigm) using only the standard 30-D
    observation interface. Eliminates any strawman comparison against non-adaptive GNC.
    """

    name = "zem_zev_v1_dob"

    DT = 0.025
    OMEGA_F = 2.5          # translational DOB bandwidth [rad/s]
    OMEGA_TAU = 4.0        # rotational DOB bandwidth [rad/s]
    GAIN_F = 0.85          # translational disturbance feedforward gain
    GAIN_TAU = 0.65        # rotational disturbance feedforward gain
    D_F_MAX = 4.5          # max compensated lateral disturbance [m/s^2]
    D_TAU_MAX = 4.5e5      # max compensated rotational disturbance [N*m]
    J_PERP_NOM = 4.5e6     # nominal pitch/roll inertia scale [kg*m^2]

    def __init__(self, env, design=None):
        super().__init__(env, design)
        d = self.device
        f64 = COMPUTE_DTYPE
        self.prev_v_xy = torch.zeros((self.num_envs, 2), device=d, dtype=f64)
        self.prev_wb_xy = torch.zeros((self.num_envs, 2), device=d, dtype=f64)
        self.prev_tau_xy = torch.zeros((self.num_envs, 2), device=d, dtype=f64)
        self.d_hat_xy = torch.zeros((self.num_envs, 2), device=d, dtype=f64)
        self.tau_hat_xy = torch.zeros((self.num_envs, 2), device=d, dtype=f64)
        self.has_prev = torch.zeros(self.num_envs, device=d, dtype=torch.bool)

    def reset_idx(self, mask):
        super().reset_idx(mask)
        self.prev_v_xy[mask] = 0.0
        self.prev_wb_xy[mask] = 0.0
        self.prev_tau_xy[mask] = 0.0
        self.d_hat_xy[mask] = 0.0
        self.tau_hat_xy[mask] = 0.0
        self.has_prev.masked_fill_(mask, False)

    @torch.no_grad()
    def actions(self, obs):
        o = _vec(obs).to(COMPUTE_DTYPE)
        wb, q, vb, p = o[:, :3], o[:, 3:7], o[:, 7:10], o[:, 10:13]
        ignited_obs = o[:, 24] > 0.5
        fuel = o[:, 25].clamp(0.0, 1.0)
        thr_obs = o[:, 26].clamp(0.0, 1.0)
        pad_c = o[:, 29] > 0.5

        m = self.M_DRY + fuel * self.FUEL_FULL
        R = _quat_to_R(q)
        v_w = torch.einsum("nij,nj->ni", R, vb)
        h = (p[:, 2] - self.REST_Z).clamp_min(0.0)
        v_dn = (-v_w[:, 2]).clamp_min(0.0)

        # ---- Update lumped translational & rotational DOB ----
        T_est = torch.where(ignited_obs, thr_obs * self.T_MAX, torch.zeros_like(thr_obs))
        a_nom_xy = (T_est / m)[:, None] * R[:, :2, 2]
        a_meas_xy = (v_w[:, :2] - self.prev_v_xy) / self.DT
        innov_f = (a_meas_xy - a_nom_xy).clamp(-8.0, 8.0)
        beta_f = (self.DT * self.OMEGA_F) / (1.0 + self.DT * self.OMEGA_F)

        alpha_meas_xy = (wb[:, :2] - self.prev_wb_xy) / self.DT
        innov_tau = (self.J_PERP_NOM * alpha_meas_xy - self.prev_tau_xy).clamp(-8.0e5, 8.0e5)
        beta_tau = (self.DT * self.OMEGA_TAU) / (1.0 + self.DT * self.OMEGA_TAU)

        valid = self.has_prev & ~pad_c & ~self.touchdown
        self.d_hat_xy = torch.where(
            valid[:, None],
            ((1.0 - beta_f) * self.d_hat_xy + beta_f * innov_f).clamp(-self.D_F_MAX, self.D_F_MAX),
            torch.where((pad_c | self.touchdown)[:, None], torch.zeros_like(self.d_hat_xy), self.d_hat_xy),
        )
        self.tau_hat_xy = torch.where(
            valid[:, None],
            ((1.0 - beta_tau) * self.tau_hat_xy + beta_tau * innov_tau).clamp(-self.D_TAU_MAX, self.D_TAU_MAX),
            torch.where((pad_c | self.touchdown)[:, None], torch.zeros_like(self.tau_hat_xy), self.tau_hat_xy),
        )

        # ---- 1. Linear-slope vertical braking profile + feedforward ----
        v_lin = self.K_H * h
        on_slope = v_lin < self.V_MAX
        v_ref_dn = torch.minimum(torch.full_like(h, self.V_MAX), v_lin).clamp_min(self.V_TOUCH)
        v_ref = -v_ref_dn
        a_ff = torch.where(on_slope & (h > 1.5), self.K_H * v_dn, torch.zeros_like(v_dn))
        a_z = self.KV_Z * (v_ref - v_w[:, 2]) + a_ff
        f_z = (a_z + self.G).clamp_min(0.0)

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

        # ---- 2. Airspeed-gated 3-D lateral homing + DOB wind-force feedforward ----
        a_xy_home = -self.KP_XY * p[:, :2] - self.KD_XY * v_w[:, :2]
        a_xy_damp = -self.KV_LAT_TERM * v_w[:, :2]
        alpha_lat = ((h - self.H_LATERAL_OFF) / 20.0).clamp(0.0, 1.0)
        alpha_spd = ((65.0 - v_dn) / 25.0).clamp(0.25, 1.0)
        a_xy = alpha_lat[:, None] * a_xy_home + (1.0 - alpha_lat[:, None]) * a_xy_damp
        dob_fade = (h / 5.0).clamp(0.0, 1.0)
        a_xy = a_xy - (self.GAIN_F * dob_fade)[:, None] * self.d_hat_xy

        f_z_att = f_z.clamp_min(self.G)
        tilt_ratio = alpha_spd * (alpha_lat * self.LAT_TILT_HI + (1.0 - alpha_lat) * self.LAT_TILT_LO)
        a_cap_abs = alpha_spd * (alpha_lat * self.A_LAT_MAX_HI + (1.0 - alpha_lat) * self.A_LAT_MAX_LO)
        lat_cap = torch.minimum(tilt_ratio * f_z_att, a_cap_abs)
        n_xy = a_xy.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        a_xy = a_xy * (lat_cap[:, None] / n_xy).clamp_max(1.0)
        a_xy = torch.where(self.touchdown[:, None], torch.zeros_like(a_xy), a_xy)

        # ---- 3. Thrust magnitude & desired body +z axis ----
        sig = torch.cat((a_xy, f_z[:, None]), -1)
        T_req = m * sig.norm(dim=-1)
        T_min = self.MIN_RATIO * self.T_MAX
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

        # ---- 4. Attitude PD + DOB torque feedforward & TVC-first allocation ----
        tau_xy_cmd = (
            self.KP_ATT * e_tilt[:, :2]
            - self.KD_ATT * wb[:, :2]
            - (self.GAIN_TAU * dob_fade)[:, None] * self.tau_hat_xy
        )
        tau = torch.cat((tau_xy_cmd, -self.KD_YAW * wb[:, 2:3]), -1)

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

        # Store previous state & commanded torque for next DOB step
        self.prev_v_xy.copy_(v_w[:, :2])
        self.prev_wb_xy.copy_(wb[:, :2])
        self.prev_tau_xy.copy_(torch.where(active_air[:, None], tau_gim + tau_fin, torch.zeros_like(tau_gim)))
        self.has_prev.fill_(True)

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
