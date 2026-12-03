"""Linear wind-wrench probe (Proposition 2 verification & Fig. 6 data).

Rolls out a trained checkpoint on held-out KXMR-test / CPER episodes, extracts
the frozen causal history embedding z_t^wind (16-D) alongside ground-truth
unmeasured wind velocity v_w(t) = (v_wx, v_wy, v_wz), fits a ridge linear probe
on the first half of episodes, and reports held-out R^2 on the second half.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJ_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = Path(__file__).resolve().parents[4] / "aerospace-rl-benchmark"
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(PROJ_ROOT / "experiments"))

from envs.calibrated_rocket import CalibratedRocketLandingEnv
from controllers.zem_zev_v1 import RocketZEMZEVV1Tuned
from methods.par_hwe import (
    CausalHistoryBuffer,
    PhaseAdaptiveGate,
    PARHWEActorCritic,
    compose_action,
)


def _ridge_r2(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, Y_te: np.ndarray, alpha: float = 1.0):
    """Closed-form Ridge regression with intercept; returns per-target R^2 and predictions."""
    xm = X_tr.mean(axis=0, keepdims=True)
    xs = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xtr = np.hstack([(X_tr - xm) / xs, np.ones((X_tr.shape[0], 1))])
    Xte = np.hstack([(X_te - xm) / xs, np.ones((X_te.shape[0], 1))])
    reg = alpha * np.eye(Xtr.shape[1])
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Y_tr)
    Y_hat = Xte @ W
    ss_res = np.sum((Y_te - Y_hat) ** 2, axis=0)
    ss_tot = np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
    r2 = 1.0 - ss_res / ss_tot
    return r2, Y_hat


@torch.no_grad()
def run_probe(ckpt_path: Path, wind: str, dryden: float, wind_scale: float, xy_half: float, num_envs: int, seed: int, backend: str):
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = CalibratedRocketLandingEnv(
        num_envs=num_envs,
        backend=backend,
        seed=seed,
        benchmark_version="v1",
        aero="realistic",
        measured_wind=wind if wind != "none" else None,
        dryden=dryden,
        domain_randomize=False,
        xy_half=xy_half,
        wind_scale=wind_scale,
    )
    dev = env.device
    obs_td = env.reset()

    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    preset = ckpt["preset"]
    guid_res = bool(preset.get("guid_res", False))
    ac = PARHWEActorCritic(
        obs_dim=30,
        act_dim=3 if guid_res else 7,
        history_len=preset["history_len"],
        include_action_history=preset["include_act"],
        latent_dim=16,
        zero_init_actor=preset["use_gnc"],
        encoder_type=preset.get("encoder_type", "cnn"),
    ).to(dev)
    ac.load_state_dict(ckpt["state_dict"], strict=False)
    ac.eval()

    gnc = RocketZEMZEVV1Tuned(env)
    gnc.reset_idx(torch.ones(num_envs, dtype=torch.bool, device=dev))
    gate = PhaseAdaptiveGate(mode=preset["gate_mode"], fixed_rho=preset["fixed_rho"]).to(dev)
    hist_buf = None
    if preset["history_len"] > 1:
        hist_buf = CausalHistoryBuffer(
            num_envs,
            history_len=preset["history_len"],
            obs_dim=30,
            act_dim=7,
            include_action=preset["include_act"],
            device=dev,
        )
        hist_buf.push(obs_td["policy"])

    done_ever = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    Z_list, O_list, W_list, H_list, EP_list, T_list = [], [], [], [], [], []

    for step in range(1800):
        obs_flat = obs_td["policy"]
        hist = hist_buf.buf if hist_buf is not None else None
        # Extract latent z_wind (if encoder exists)
        if ac.encoder is not None and hist is not None:
            h_norm = hist.clone()
            h_norm[..., : ac.obs_dim] = (
                (h_norm[..., : ac.obs_dim] - ac.obs_mean) / ac.obs_var.sqrt().clamp_min(1e-2)
            ).clamp(-10.0, 10.0)
            z_wind = ac.encoder(h_norm)
        else:
            z_wind = torch.zeros((num_envs, 16), device=dev)

        # Read ground-truth wind applied to the plant (shear + Dryden)
        if getattr(env.plant, "wind", None) is not None:
            w_true = env.plant.wind.clone()
        else:
            w_true = torch.zeros((num_envs, 3), device=dev)

        active = (~done_ever) & (obs_flat[:, 12] > 2.0) & (step >= 16)
        if active.any() and (step % 4 == 0):
            idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
            Z_list.append(z_wind[idx].cpu().numpy())
            O_list.append(obs_flat[idx].cpu().numpy())
            W_list.append(w_true[idx].cpu().numpy())
            H_list.append(obs_flat[idx, 12].cpu().numpy())
            EP_list.append(idx.cpu().numpy())
            T_list.append(np.full(idx.shape[0], step * 0.025, dtype=np.float32))

        u_det = ac.act_inference(obs_flat, hist)
        lam = gate(obs_flat)
        if guid_res:
            act = gnc.actions(obs_td, a_guid_res=lam * torch.tanh(u_det))
        else:
            a_gnc = gnc.actions(obs_td)
            act = compose_action(a_gnc, u_det, lam)

        obs_td, _, term, trunc, _ = env.step(act)
        done = term | trunc
        done_ever |= done
        if hist_buf is not None:
            hist_buf.push(obs_td["policy"], act)
            if done.any():
                hist_buf.reset_idx(done)
        if done.any():
            gnc.reset_idx(done)
        if done_ever.all():
            break

    Z = np.concatenate(Z_list, axis=0)
    O = np.concatenate(O_list, axis=0)
    W = np.concatenate(W_list, axis=0)
    H = np.concatenate(H_list, axis=0)
    EP = np.concatenate(EP_list, axis=0)
    T = np.concatenate(T_list, axis=0)
    W_norm = np.linalg.norm(W[:, :2], axis=1, keepdims=True)
    Y = np.hstack([W[:, :2], W_norm, W[:, 2:3]])  # [vwx, vwy, |vw_xy|, vwz]

    tr = EP < (num_envs // 2)
    te = ~tr

    r2_z, yhat_z = _ridge_r2(Z[tr], Y[tr], Z[te], Y[te], alpha=1.0)
    r2_o, yhat_o = _ridge_r2(O[tr], Y[tr], O[te], Y[te], alpha=1.0)
    r2_zo, _ = _ridge_r2(np.hstack([O[tr], Z[tr]]), Y[tr], np.hstack([O[te], Z[te]]), Y[te], alpha=1.0)

    # Save one clean held-out episode trace (first held-out ep) for time-series visualization
    ep0 = int(num_envs // 2)
    m0 = EP[te] == ep0
    ep0_trace = {
        "t": T[te][m0].tolist(),
        "h": H[te][m0].tolist(),
        "vwx_true": Y[te][m0, 0].tolist(),
        "vwy_true": Y[te][m0, 1].tolist(),
        "vwxy_true": Y[te][m0, 2].tolist(),
        "vwx_hat_z": yhat_z[m0, 0].tolist(),
        "vwy_hat_z": yhat_z[m0, 1].tolist(),
        "vwxy_hat_z": yhat_z[m0, 2].tolist(),
        "vwxy_hat_o": yhat_o[m0, 2].tolist(),
    }

    # Subsample up to 600 held-out scatter points
    rng = np.random.default_rng(42)
    n_te = int(te.sum())
    sel = rng.choice(n_te, size=min(600, n_te), replace=False)

    return {
        "method": ckpt["method"],
        "ckpt": str(ckpt_path),
        "wind": wind,
        "wind_scale": wind_scale,
        "n_samples_train": int(tr.sum()),
        "n_samples_test": n_te,
        "r2_z_wind": {
            "vwx": float(r2_z[0]),
            "vwy": float(r2_z[1]),
            "vw_xy_mag": float(r2_z[2]),
            "vwz": float(r2_z[3]),
            "xy_mean": float(0.5 * (r2_z[0] + r2_z[1])),
        },
        "r2_obs_only": {
            "vwx": float(r2_o[0]),
            "vwy": float(r2_o[1]),
            "vw_xy_mag": float(r2_o[2]),
            "vwz": float(r2_o[3]),
            "xy_mean": float(0.5 * (r2_o[0] + r2_o[1])),
        },
        "r2_obs_plus_z": {
            "vwx": float(r2_zo[0]),
            "vwy": float(r2_zo[1]),
            "vw_xy_mag": float(r2_zo[2]),
            "vwz": float(r2_zo[3]),
            "xy_mean": float(0.5 * (r2_zo[0] + r2_zo[1])),
        },
        "scatter_sample": {
            "vwx_true": Y[te][sel, 0].tolist(),
            "vwx_hat_z": yhat_z[sel, 0].tolist(),
            "vwy_true": Y[te][sel, 1].tolist(),
            "vwy_hat_z": yhat_z[sel, 1].tolist(),
            "vwxy_true": Y[te][sel, 2].tolist(),
            "vwxy_hat_z": yhat_z[sel, 2].tolist(),
        },
        "ep0_trace": ep0_trace,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--wind", type=str, default="kxmr-test")
    p.add_argument("--dryden", type=float, default=0.20)
    p.add_argument("--wind-scale", type=float, default=0.35)
    p.add_argument("--xy-half", type=float, default=14.0)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--backend", type=str, default="gpu")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    res = run_probe(args.ckpt, args.wind, args.dryden, args.wind_scale, args.xy_half, args.num_envs, args.seed, args.backend)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(
        f"[wind_probe] {res['method']} | R2(z_wind) xy={res['r2_z_wind']['xy_mean']:.3f} "
        f"(vx={res['r2_z_wind']['vwx']:.3f}, vy={res['r2_z_wind']['vwy']:.3f}, |vxy|={res['r2_z_wind']['vw_xy_mag']:.3f}) "
        f"| R2(obs) xy={res['r2_obs_only']['xy_mean']:.3f} | R2(obs+z) xy={res['r2_obs_plus_z']['xy_mean']:.3f}"
    )


if __name__ == "__main__":
    main()
