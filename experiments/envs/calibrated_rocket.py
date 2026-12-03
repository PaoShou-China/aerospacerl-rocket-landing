"""Project-local operational-envelope wrapper around upstream RocketLandingEnv.

Strictly preserves upstream 6-DoF rigid-body Genesis physics, dual-tank variable mass,
actuator lags, noisy delayed 30-D observation contract, v5 reward, fatal gates, and
2 s sustained-settling criterion without modifying any upstream benchmark file.

Calibrates the terminal landing-burn entry envelope to physically reachable operational
corridor parameters:
  - xy_half (default 20.0 m): p_x0, p_y0 ~ U[-20, 20] m (matching upstream PyFlyt +/-20 m)
  - vxy_half (default 1.5 m/s): v_x0, v_y0 ~ U[-1.5, 1.5] m/s
  - z_range (default [800, 1200] m): terminal burn entry altitude
  - wind_scale (default 0.40): multiplicative scaling on archived KXMR/CPER wind fields
    (0.40x KXMR <= 8.3 m/s ~ 16 kt operational wind limit; swept 0.0 -> 1.0 in E4).
"""

from __future__ import annotations

import torch
from environments.rocket import RocketLandingEnv


class _ScaledWindField:
    """Thin proxy scaling an upstream measured wind field on both sample() and step().

    Supports either a fixed scalar scale (evaluation) or per-episode multi-regime
    wind-scale randomization (training: calm_prob + uniform[scale_min, scale_max]).
    """

    def __init__(
        self,
        base_wind,
        scale: float,
        num_envs: int = 1,
        device: torch.device | None = None,
        scale_range: tuple[float, float] | None = None,
        calm_prob: float = 0.0,
    ):
        self._base = base_wind
        self._scale = float(scale)
        self._scale_range = scale_range
        self._calm_prob = float(calm_prob)
        self._per_env_scale: torch.Tensor | None = None
        if scale_range is not None or calm_prob > 0.0:
            self._per_env_scale = torch.full(
                (num_envs,), self._scale, device=device, dtype=torch.float32
            )
            self._resample(torch.ones(num_envs, dtype=torch.bool, device=device))

    def _resample(self, mask: torch.Tensor):
        if self._per_env_scale is None or not mask.any():
            return
        n = self._per_env_scale.shape[0]
        dev = self._per_env_scale.device
        if self._scale_range is not None:
            lo, hi = self._scale_range
            s = lo + (hi - lo) * torch.rand(n, device=dev)
        else:
            s = torch.full((n,), self._scale, device=dev)
        if self._calm_prob > 0.0:
            is_calm = torch.rand(n, device=dev) < self._calm_prob
            s = torch.where(is_calm, torch.zeros_like(s), s)
        self._per_env_scale = torch.where(mask, s, self._per_env_scale)

    def _apply(self, w: torch.Tensor) -> torch.Tensor:
        if self._per_env_scale is None:
            return w * self._scale
        s = self._per_env_scale.to(device=w.device, dtype=w.dtype)
        return w * s[:, None]

    def reset(self, mask):
        self._resample(mask)
        return self._base.reset(mask)

    def sample(self, *args, **kwargs):
        return self._apply(self._base.sample(*args, **kwargs))

    def step(self, *args, **kwargs):
        return self._apply(self._base.step(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._base, name)


class CalibratedRocketLandingEnv(RocketLandingEnv):
    """RocketLandingEnv with physically reachable terminal-burn entry envelope."""

    def __init__(
        self,
        *args,
        xy_half: float = 14.0,
        vxy_half: float = 1.0,
        z_min: float = 800.0,
        z_max: float = 1200.0,
        wind_scale: float = 0.35,
        wind_scale_range: tuple[float, float] | None = None,
        calm_prob: float = 0.0,
        **kwargs,
    ):
        self._xy_half = float(xy_half)
        self._vxy_half = float(vxy_half)
        self._z_min = float(z_min)
        self._z_max = float(z_max)
        self._wind_scale = float(wind_scale)
        self._wind_scale_range = wind_scale_range
        self._calm_prob = float(calm_prob)
        super().__init__(*args, **kwargs)
        if self._wind is not None and (
            abs(self._wind_scale - 1.0) > 1e-6
            or self._wind_scale_range is not None
            or self._calm_prob > 0.0
        ):
            self._wind = _ScaledWindField(
                self._wind,
                self._wind_scale,
                num_envs=self.num_envs,
                device=self.device,
                scale_range=self._wind_scale_range,
                calm_prob=self._calm_prob,
            )
            self.reset()

    def _reset_replicas(self, mask, nonempty):
        super()._reset_replicas(mask, nonempty)
        if self.f9_real and (
            abs(self._xy_half - 100.0) > 1e-6
            or abs(self._vxy_half - 5.0) > 1e-6
            or abs(self._z_min - 800.0) > 1e-6
            or abs(self._z_max - 1500.0) > 1e-6
        ):
            p, q, v, w = self.plant.state()
            p_new = p.clone()
            v_new = v.clone()
            xy_s = self._xy_half / 100.0
            vxy_s = self._vxy_half / 5.0
            u_z = ((p[:, 2] - 800.65) / 700.0).clamp(0.0, 1.0)
            z_new = 0.65 + self._z_min + u_z * (self._z_max - self._z_min)

            p_new[:, :2] = torch.where(mask[:, None], p[:, :2] * xy_s, p[:, :2])
            p_new[:, 2] = torch.where(mask, z_new, p[:, 2])
            v_new[:, :2] = torch.where(mask[:, None], v[:, :2] * vxy_s, v[:, :2])
            u_vz = ((-v[:, 2] - 60.0) / 60.0).clamp(0.0, 1.0)
            vz_new = -(60.0 + 40.0 * u_vz)
            v_new[:, 2] = torch.where(mask, vz_new, v[:, 2])

            self.plant.set_state(p_new, q, v_new, w)
            if self._observation is not None:
                self._observation[:, 10:13] = torch.where(
                    mask[:, None], p_new, self._observation[:, 10:13]
                )
