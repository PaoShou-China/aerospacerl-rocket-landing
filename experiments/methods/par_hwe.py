"""PAR-HWE: Physics-Guided Phase-Adaptive Residual Control with Short-History Wind Encoder.

Implements the exact mathematical specification in research/TECHNICAL_SPEC.md:
  - CausalHistoryBuffer: device-resident ring buffer W_t of shape (N, H, D_in),
    strictly zeroed on episode reset, supporting H=1 (Markov), obs-only, and full
    state-action history (30 + 7 = 37 dims) without modifying the 30-D env contract.
  - PhaseAdaptiveGate: smooth physics-derived per-channel authority Lambda(h, v_z, c_pad)
    with zero residual excitation on pad contact (Proposition 1), plus fixed-rho mode
    for residual_ppo and E3 ablations.
  - PARHWEActorCritic: Causal 1-D CNN Wind Encoder E_phi (d_z=16) + zero-initialized
    2-layer MLP Actor/Critic ([256, 128], ELU).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class CausalHistoryBuffer:
    """Device-resident sliding window of (obs, prev_action) pairs."""

    def __init__(
        self,
        num_envs: int,
        history_len: int = 16,
        obs_dim: int = 30,
        act_dim: int = 7,
        include_action: bool = True,
        device: torch.device | str = "cpu",
    ):
        self.num_envs = int(num_envs)
        self.history_len = int(history_len)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.include_action = bool(include_action)
        self.feat_dim = obs_dim + (act_dim if include_action else 0)
        self.device = torch.device(device)
        self.buf = torch.zeros(
            (self.num_envs, self.history_len, self.feat_dim),
            device=self.device,
            dtype=torch.float32,
        )
        self.last_act = torch.zeros(
            (self.num_envs, self.act_dim), device=self.device, dtype=torch.float32
        )

    def reset_idx(self, mask: torch.Tensor):
        if mask is None:
            self.buf.zero_()
            self.last_act.zero_()
            return
        m = mask.to(self.device, dtype=torch.bool)
        if m.any():
            self.buf[m] = 0.0
            self.last_act[m] = 0.0

    def push(self, obs: torch.Tensor, prev_act: torch.Tensor | None = None) -> torch.Tensor:
        if prev_act is not None:
            self.last_act.copy_(prev_act.to(self.device, dtype=torch.float32))
        o = obs.to(self.device, dtype=torch.float32)
        feat = torch.cat((o, self.last_act), dim=-1) if self.include_action else o
        if self.history_len > 1:
            self.buf[:, :-1].copy_(self.buf[:, 1:].clone())
        self.buf[:, -1].copy_(feat)
        return self.buf

    def current(self) -> torch.Tensor:
        return self.buf


class PhaseAdaptiveGate(nn.Module):
    """Physics-guided phase-adaptive residual authority Lambda(h_t, c_pad_t) in R^7.

    Supports both:
      - mode='adaptive': smooth altitude & pad-contact gating (Eqs. 3-4 of TECHNICAL_SPEC.md)
      - mode='fixed': constant scalar rho across all channels (for residual_ppo & E3 ablations)
    """

    def __init__(
        self,
        mode: str = "adaptive",
        fixed_rho: float = 0.25,
        h_tr: float = 80.0,
        delta_h: float = 25.0,
        h_cut: float = 1.5,
        delta_cut: float = 0.5,
        rest_z: float = 0.65,
        rho_fin_hi: float = 0.40,
        rho_fin_lo: float = 0.15,
        rho_ign: float = 0.10,
        rho_thr: float = 0.25,
        rho_gim_hi: float = 0.25,
        rho_gim_lo: float = 0.35,
    ):
        super().__init__()
        if mode not in ("adaptive", "fixed", "guid_adaptive", "guid_adaptive_v3", "guid_fixed"):
            raise ValueError(f"Unknown gate mode: {mode}")
        self.mode = mode
        self.fixed_rho = float(fixed_rho)
        self.h_tr = float(h_tr)
        self.delta_h = float(delta_h)
        self.h_cut = float(h_cut)
        self.delta_cut = float(delta_cut)
        self.rest_z = float(rest_z)
        self.rho_fin_hi = float(rho_fin_hi)
        self.rho_fin_lo = float(rho_fin_lo)
        self.rho_ign = float(rho_ign)
        self.rho_thr = float(rho_thr)
        self.rho_gim_hi = float(rho_gim_hi)
        self.rho_gim_lo = float(rho_gim_lo)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        n = obs.shape[0]
        dev, dt = obs.device, obs.dtype
        if self.mode == "fixed":
            return torch.full((n, 7), self.fixed_rho, device=dev, dtype=dt)
        if self.mode == "guid_fixed":
            return torch.full((n, 3), self.fixed_rho, device=dev, dtype=dt)

        h = (obs[:, 12] - self.rest_z).clamp_min(0.0)
        c_pad = (obs[:, 29] > 0.5).to(dt)
        sig_hi = torch.sigmoid((h - self.h_tr) / self.delta_h)
        sig_touch = (1.0 - c_pad) * torch.sigmoid((h - self.h_cut) / self.delta_cut)

        if self.mode == "guid_adaptive":
            lam_xy = (0.85 * sig_hi + 0.35 * (1.0 - sig_hi)) * sig_touch
            lam_z = 0.40 * sig_touch
            return torch.stack((lam_xy, lam_xy, lam_z), dim=-1)

        if self.mode == "guid_adaptive_v3":
            # Pendulum-safe 3-D guidance acceleration authority (0.85 -> 0.35 m/s^2)
            # with terminal attitude-leveling taper (h_cut_lat = 8 m) and exact pad cutoff.
            sig_lat_touch = (1.0 - c_pad) * torch.sigmoid((h - 8.0) / 3.0)
            lam_xy = (0.85 * sig_hi + 0.35 * (1.0 - sig_hi)) * sig_lat_touch
            lam_z = 0.40 * sig_touch
            return torch.stack((lam_xy, lam_xy, lam_z), dim=-1)

        lam_fin = (self.rho_fin_hi * sig_hi + self.rho_fin_lo * (1.0 - sig_hi)) * sig_touch
        lam_ign = self.rho_ign * sig_touch
        lam_thr = self.rho_thr * sig_touch
        lam_gim = (self.rho_gim_hi * sig_hi + self.rho_gim_lo * (1.0 - sig_hi)) * sig_touch

        return torch.stack(
            (lam_fin, lam_fin, lam_fin, lam_ign, lam_thr, lam_gim, lam_gim), dim=-1
        )


class CausalWindEncoder(nn.Module):
    """Lightweight 2-layer dilated causal 1-D CNN inferring latent wind embedding z_t^wind.

    Fuses causal endpoint features h^{(2)}_t (capturing instantaneous wind-wrench increments)
    with temporal mean pooling (capturing O(1/H) noise-filtered steady crosswind).
    """

    def __init__(self, in_dim: int = 37, latent_dim: int = 16):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, 64, kernel_size=3, dilation=1, padding=0)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, dilation=2, padding=0)
        self.act = nn.ELU()
        self.proj = nn.Linear(64, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # history: (N, H, D_in) -> (N, D_in, H)
        x = history.transpose(1, 2)
        # Strict causal left-padding: (kernel_size - 1) * dilation
        x = nn.functional.pad(x, (2, 0))
        x = self.act(self.conv1(x))
        x = nn.functional.pad(x, (4, 0))
        x = self.act(self.conv2(x))
        feat = torch.cat((x[:, :, -1], x.mean(dim=-1)), dim=-1)
        return self.norm(self.proj(feat))


class GRUWindEncoder(nn.Module):
    """Recurrent GRU history encoder for strong gru_residual_ppo baseline."""

    def __init__(self, in_dim: int = 37, hidden_dim: int = 64, latent_dim: int = 16):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, num_layers=1, batch_first=True)
        self.proj = nn.Linear(hidden_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # history: (N, H, D_in) -> last hidden state (N, hidden_dim)
        _, h_n = self.gru(history)
        return self.norm(self.proj(h_n[-1]))


class PARHWEActorCritic(nn.Module):
    """Actor-Critic supporting PAR-HWE, GRU residual, Markov residual_ppo, and scratch PPO."""

    def __init__(
        self,
        obs_dim: int = 30,
        act_dim: int = 7,
        history_len: int = 16,
        include_action_history: bool = True,
        latent_dim: int = 16,
        hidden_dims: tuple[int, int] = (256, 128),
        init_log_std: float = -1.2,
        zero_init_actor: bool = True,
        encoder_type: str = "cnn",
        hist_act_dim: int = 7,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hist_act_dim = hist_act_dim
        self.history_len = history_len
        self.use_history = history_len > 1
        self.latent_dim = latent_dim if self.use_history else 0
        self.encoder_type = encoder_type

        if self.use_history:
            in_dim = obs_dim + (hist_act_dim if include_action_history else 0)
            if encoder_type == "gru":
                self.encoder = GRUWindEncoder(in_dim=in_dim, latent_dim=latent_dim)
            else:
                self.encoder = CausalWindEncoder(in_dim=in_dim, latent_dim=latent_dim)
            # Training-only auxiliary head predicting normalized 3-D wind vector (never used at test time)
            self.wind_aux_head = nn.Linear(latent_dim, 3)
        else:
            self.encoder = None
            self.wind_aux_head = None

        # Running observation normalization (updated during training only)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

        in_mlp = obs_dim + self.latent_dim
        self.actor_net = nn.Sequential(
            nn.Linear(in_mlp, hidden_dims[0]),
            nn.ELU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ELU(),
        )
        self.actor_head = nn.Linear(hidden_dims[1], act_dim)
        if zero_init_actor:
            nn.init.zeros_(self.actor_head.weight)
            nn.init.zeros_(self.actor_head.bias)

        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

        self.critic_net = nn.Sequential(
            nn.Linear(in_mlp, hidden_dims[0]),
            nn.ELU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ELU(),
            nn.Linear(hidden_dims[1], 1),
        )

    @torch.no_grad()
    def update_obs_norm(self, obs: torch.Tensor):
        batch_mean = obs.mean(dim=0)
        batch_var = obs.var(dim=0, unbiased=False)
        batch_count = obs.shape[0]
        delta = batch_mean - self.obs_mean
        tot = self.obs_count + batch_count
        new_mean = self.obs_mean + delta * (batch_count / tot)
        m_a = self.obs_var * self.obs_count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.obs_count * batch_count / tot)
        self.obs_mean.copy_(new_mean)
        self.obs_var.copy_((m2 / tot).clamp_min(1e-4))
        self.obs_count.copy_(tot)

    def _normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return ((obs - self.obs_mean) / self.obs_var.sqrt().clamp_min(1e-2)).clamp(-10.0, 10.0)

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        h_norm = history.clone()
        h_norm[..., : self.obs_dim] = (
            (h_norm[..., : self.obs_dim] - self.obs_mean)
            / self.obs_var.sqrt().clamp_min(1e-2)
        ).clamp(-10.0, 10.0)
        return self.encoder(h_norm)

    def _features(self, obs: torch.Tensor, history: torch.Tensor | None) -> torch.Tensor:
        o_norm = self._normalize_obs(obs)
        if self.encoder is not None and history is not None:
            z_wind = self.encode_history(history)
            return torch.cat((o_norm, z_wind), dim=-1)
        return o_norm

    def forward(self, obs: torch.Tensor, history: torch.Tensor | None = None):
        feat = self._features(obs, history)
        mean = self.actor_head(self.actor_net(feat))
        value = self.critic_net(feat).squeeze(-1)
        std = self.log_std.clamp(-3.5, -0.2).exp().expand_as(mean)
        return mean, std, value

    @torch.no_grad()
    def act_inference(self, obs: torch.Tensor, history: torch.Tensor | None = None) -> torch.Tensor:
        mean, _, _ = self.forward(obs, history)
        return mean

    def act_and_value(self, obs: torch.Tensor, history: torch.Tensor | None = None):
        mean, std, value = self.forward(obs, history)
        dist = torch.distributions.Normal(mean, std)
        u = dist.sample()
        log_prob = dist.log_prob(u).sum(dim=-1)
        return u, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, history: torch.Tensor | None, u: torch.Tensor
    ):
        mean, std, value = self.forward(obs, history)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(u).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value


def compose_action(
    a_gnc: torch.Tensor | None,
    u: torch.Tensor,
    gate_lambda: torch.Tensor | None,
) -> torch.Tensor:
    """Compose final 7-D action a_t = clip(a_gnc + Lambda_t * tanh(u_t), -1, 1)."""
    if a_gnc is None:
        return torch.tanh(u).clamp(-1.0, 1.0)
    delta = gate_lambda * torch.tanh(u)
    return (a_gnc + delta).clamp(-1.0, 1.0)
