"""Unified, fair PPO training script for PAR-HWE, baselines, and E3 ablations.

All learned methods share identical PPO hyperparameters, environment contract
(RocketLandingEnv v1, aero='realistic', measured_wind='kxmr-train', dryden=0.3),
and manifest logging (experiments/manifest.schema.json).

Zero modifications to upstream aerospace-rl-benchmark.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJ_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = Path(__file__).resolve().parents[4] / "aerospace-rl-benchmark"
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(PROJ_ROOT / "experiments"))

from algorithms.performance import configure_backend, enable_environment
from environments.rocket import RocketLandingEnv
from envs.calibrated_rocket import CalibratedRocketLandingEnv
from controllers.zem_zev_v1 import RocketZEMZEVV1Tuned
from methods.par_hwe import (
    CausalHistoryBuffer,
    PhaseAdaptiveGate,
    PARHWEActorCritic,
    compose_action,
)

METHOD_PRESETS = {
    "aerogate": dict(history_len=16, include_act=True, gate_mode="guid_adaptive", fixed_rho=0.85, use_gnc=True, bc_pretrain=False, encoder_type="cnn", guid_res=True),
    "aerogate_v3": dict(history_len=16, include_act=True, gate_mode="guid_adaptive_v3", fixed_rho=0.95, use_gnc=True, bc_pretrain=False, encoder_type="cnn", guid_res=True),
    "aerogate_gru": dict(history_len=16, include_act=True, gate_mode="guid_adaptive", fixed_rho=0.85, use_gnc=True, bc_pretrain=False, encoder_type="gru", guid_res=True),
    "aerogate_no_hist": dict(history_len=1, include_act=False, gate_mode="guid_adaptive", fixed_rho=0.85, use_gnc=True, bc_pretrain=False, encoder_type="cnn", guid_res=True),
    "aerogate_no_act_hist": dict(history_len=16, include_act=False, gate_mode="guid_adaptive", fixed_rho=0.85, use_gnc=True, bc_pretrain=False, encoder_type="cnn", guid_res=True),
    "aerogate_fixed_gate": dict(history_len=16, include_act=True, gate_mode="guid_fixed", fixed_rho=0.85, use_gnc=True, bc_pretrain=False, encoder_type="cnn", guid_res=True),
    "par_hwe": dict(history_len=16, include_act=True, gate_mode="adaptive", fixed_rho=0.25, use_gnc=True, bc_pretrain=False, encoder_type="cnn"),
    "gru_residual_ppo": dict(history_len=16, include_act=True, gate_mode="fixed", fixed_rho=0.25, use_gnc=True, bc_pretrain=False, encoder_type="gru"),
    "residual_ppo": dict(history_len=1, include_act=False, gate_mode="fixed", fixed_rho=0.25, use_gnc=True, bc_pretrain=False, encoder_type="cnn"),
    "ppo_scratch": dict(history_len=1, include_act=False, gate_mode="fixed", fixed_rho=1.0, use_gnc=False, bc_pretrain=False, encoder_type="cnn"),
    "bc_ppo": dict(history_len=1, include_act=False, gate_mode="fixed", fixed_rho=1.0, use_gnc=False, bc_pretrain=True, encoder_type="cnn"),
    "ablate_no_hist": dict(history_len=1, include_act=False, gate_mode="adaptive", fixed_rho=0.25, use_gnc=True, bc_pretrain=False, encoder_type="cnn"),
    "ablate_fixed_rho010": dict(history_len=16, include_act=True, gate_mode="fixed", fixed_rho=0.10, use_gnc=True, bc_pretrain=False, encoder_type="cnn"),
    "ablate_fixed_rho025": dict(history_len=16, include_act=True, gate_mode="fixed", fixed_rho=0.25, use_gnc=True, bc_pretrain=False, encoder_type="cnn"),
    "ablate_fixed_rho040": dict(history_len=16, include_act=True, gate_mode="fixed", fixed_rho=0.40, use_gnc=True, bc_pretrain=False, encoder_type="cnn"),
    "ablate_no_act_hist": dict(history_len=16, include_act=False, gate_mode="adaptive", fixed_rho=0.25, use_gnc=True, bc_pretrain=False, encoder_type="cnn"),
    "ablate_no_gnc": dict(history_len=16, include_act=True, gate_mode="fixed", fixed_rho=1.0, use_gnc=False, bc_pretrain=False, encoder_type="cnn"),
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def bc_warmstart_actor(ac, env, gnc_ctrl, steps=400, epochs=25, batch_size=2048, lr=1e-3):
    """Collect (obs, a_gnc) demonstrations on training env and fit actor mean via MSE."""
    obs_list, act_list = [], []
    obs_td = env.reset()
    gnc_ctrl.reset_idx(torch.ones(env.num_envs, dtype=torch.bool, device=env.device))
    for _ in range(steps):
        o = obs_td["policy"].clone()
        a = gnc_ctrl.actions(obs_td)
        obs_list.append(o)
        act_list.append(a.clamp(-0.98, 0.98))
        obs_td, _, term, trunc, _ = env.step(a)
        gnc_ctrl.reset_idx(term | trunc)
    X = torch.cat(obs_list, dim=0)
    Y = torch.cat(act_list, dim=0)
    # Inverse tanh target since compose_action applies tanh(u) when a_gnc is None
    Y_u = torch.atanh(Y)
    ac.update_obs_norm(X)
    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    n = X.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=X.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            mean, _, _ = ac.forward(X[idx], None)
            loss = nn.functional.mse_loss(mean, Y_u[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return int(n)


def train(args):
    preset = METHOD_PRESETS[args.method]
    t_start = datetime.now(timezone.utc).isoformat()
    wall0 = time.perf_counter()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.backend == "gpu":
        configure_backend()

    ws_range = (
        (args.wind_scale_min, args.wind_scale_max)
        if (args.wind_scale_min is not None and args.wind_scale_max is not None)
        else None
    )
    env = CalibratedRocketLandingEnv(
        num_envs=args.num_envs,
        backend=args.backend,
        seed=args.seed,
        benchmark_version="v1",
        aero="realistic",
        measured_wind=args.train_wind,
        dryden=args.train_dryden,
        xy_half=args.xy_half,
        wind_scale=args.wind_scale,
        wind_scale_range=ws_range,
        calm_prob=args.calm_prob,
    )
    if args.backend == "gpu":
        enable_environment(env, compile_step=False, compile_aerodynamics=False)

    dev = env.device
    guid_res = bool(preset.get("guid_res", False))
    act_dim_pol = 3 if guid_res else 7
    gnc = RocketZEMZEVV1Tuned(env) if (preset["use_gnc"] or preset["bc_pretrain"]) else None
    gate = PhaseAdaptiveGate(mode=preset["gate_mode"], fixed_rho=preset["fixed_rho"]).to(dev)
    ac = PARHWEActorCritic(
        obs_dim=30,
        act_dim=act_dim_pol,
        history_len=preset["history_len"],
        include_action_history=preset["include_act"],
        latent_dim=16,
        init_log_std=args.init_log_std if preset["use_gnc"] else -0.5,
        zero_init_actor=preset["use_gnc"],
        encoder_type=preset.get("encoder_type", "cnn"),
    ).to(dev)

    bc_transitions = 0
    if preset["bc_pretrain"]:
        print(f"[bc] collecting warmstart demos for {args.method}...", flush=True)
        bc_transitions = bc_warmstart_actor(ac, env, gnc, steps=args.bc_steps)
        gnc = None  # bc_ppo runs standalone after warmstart
        print(f"[bc] pretraining complete ({bc_transitions} transitions)", flush=True)

    hist_buf = (
        CausalHistoryBuffer(
            args.num_envs,
            history_len=preset["history_len"],
            obs_dim=30,
            act_dim=7,
            include_action=preset["include_act"],
            device=dev,
        )
        if preset["history_len"] > 1
        else None
    )

    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.updates, 1), eta_min=args.lr * 0.1
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoint"
    ckpt_dir.mkdir(exist_ok=True)

    cfg = {
        "project_id": "TAES-RL-ROCKET-WIND",
        "experiment_id": args.exp_id,
        "run_id": args.run_id,
        "method": args.method,
        "preset": preset,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "updates": args.updates,
        "steps_per_env": args.steps_per_env,
        "train_wind": args.train_wind,
        "train_dryden": args.train_dryden,
        "lr": args.lr,
        "gamma": args.gamma,
        "lam": args.lam,
        "clip_param": args.clip_param,
        "entropy_coef": args.entropy_coef,
        "epochs": args.ppo_epochs,
        "minibatches": args.minibatches,
        "bc_transitions": bc_transitions,
    }
    cfg_bytes = json.dumps(cfg, indent=2).encode("utf-8")
    (out_dir / "config.json").write_bytes(cfg_bytes)

    obs_td = env.reset()
    if gnc is not None:
        gnc.reset_idx(torch.ones(args.num_envs, dtype=torch.bool, device=dev))
    if hist_buf is not None:
        hist_buf.reset_idx(None)
        hist_buf.push(obs_td["policy"])

    T = args.steps_per_env
    N = args.num_envs
    obs_buf = torch.zeros((T, N, 30), device=dev, dtype=torch.float32)
    hist_roll = (
        torch.zeros((T, N, preset["history_len"], hist_buf.feat_dim), device=dev, dtype=torch.float32)
        if hist_buf is not None
        else None
    )
    u_buf = torch.zeros((T, N, act_dim_pol), device=dev, dtype=torch.float32)
    logp_buf = torch.zeros((T, N), device=dev, dtype=torch.float32)
    rew_buf = torch.zeros((T, N), device=dev, dtype=torch.float32)
    done_buf = torch.zeros((T, N), device=dev, dtype=torch.float32)
    val_buf = torch.zeros((T, N), device=dev, dtype=torch.float32)
    timeout_buf = torch.zeros((T, N), device=dev, dtype=torch.float32)
    wind_buf = torch.zeros((T, N, 3), device=dev, dtype=torch.float32)

    curve_rows = []
    prev_ep = 0
    prev_suc = 0
    prev_ret_sum = 0.0
    best_score = -1e9
    recent_srs = []
    ckpt_dir = out_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for upd in range(1, args.updates + 1):
        with torch.no_grad():
            for t in range(T):
                o = obs_td["policy"]
                obs_buf[t].copy_(o)
                h_cur = hist_buf.current() if hist_buf is not None else None
                if hist_roll is not None:
                    hist_roll[t].copy_(h_cur)

                u, logp, val = ac.act_and_value(o, h_cur)
                lam_g = gate(o) if gnc is not None else None
                if guid_res:
                    a_guid = lam_g * torch.tanh(u)
                    a_env = gnc.actions(obs_td, a_guid_res=a_guid)
                else:
                    a_gnc = gnc.actions(obs_td) if gnc is not None else None
                    a_env = compose_action(a_gnc, u, lam_g)

                u_buf[t].copy_(u)
                logp_buf[t].copy_(logp)
                val_buf[t].copy_(val)

                obs_td, rew, term, trunc, extras = env.step(a_env)
                done = term | trunc
                # Internal reward scaling (1/100) prevents O(1e5) critic vf_loss from
                # drowning out O(1e-2) actor policy gradients under shared gradient clipping.
                rew_buf[t].copy_(rew * args.rew_scale)
                done_buf[t].copy_(done.float())
                timeout_buf[t].copy_(extras["time_outs"].float())
                if getattr(env.plant, "wind", None) is not None:
                    wind_buf[t].copy_(env.plant.wind.to(dtype=torch.float32) / 10.0)
                else:
                    wind_buf[t].zero_()

                if gnc is not None:
                    gnc.reset_idx(done)
                if hist_buf is not None:
                    hist_buf.reset_idx(done)
                    hist_buf.push(obs_td["policy"], torch.where(done[:, None], torch.zeros_like(a_env), a_env))

            # Bootstrap value
            o_last = obs_td["policy"]
            h_last = hist_buf.current() if hist_buf is not None else None
            _, _, last_val = ac.forward(o_last, h_last)

            # GAE
            adv = torch.zeros_like(rew_buf)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                next_v = last_val if t == T - 1 else val_buf[t + 1]
                non_term = 1.0 - done_buf[t]
                # Timeout bootstrap: add gamma * next_v on pure timeouts
                r_eff = rew_buf[t] + args.gamma * val_buf[t] * timeout_buf[t]
                delta = r_eff + args.gamma * next_v * non_term - val_buf[t]
                gae = delta + args.gamma * args.lam * non_term * gae
                adv[t] = gae
            ret = adv + val_buf

        # Update running obs stats
        ac.update_obs_norm(obs_buf.reshape(-1, 30))

        # Flatten batch
        b_obs = obs_buf.reshape(-1, 30)
        b_hist = hist_roll.reshape(-1, preset["history_len"], hist_buf.feat_dim) if hist_roll is not None else None
        b_u = u_buf.reshape(-1, act_dim_pol)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret.reshape(-1)
        b_wind = wind_buf.reshape(-1, 3)

        batch_size = b_obs.shape[0]
        mb_size = batch_size // args.minibatches
        pg_loss_acc, vf_loss_acc, ent_acc, kl_acc = 0.0, 0.0, 0.0, 0.0
        n_mb = 0
        stop_ppo = False
        for _ in range(args.ppo_epochs):
            if stop_ppo:
                break
            perm = torch.randperm(batch_size, device=dev)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                new_logp, ent, new_val = ac.evaluate_actions(
                    b_obs[idx], b_hist[idx] if b_hist is not None else None, b_u[idx]
                )
                log_ratio = new_logp - b_logp[idx]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                if args.target_kl > 0.0 and approx_kl > 1.5 * args.target_kl:
                    stop_ppo = True
                    break
                surr1 = ratio * b_adv[idx]
                surr2 = ratio.clamp(1.0 - args.clip_param, 1.0 + args.clip_param) * b_adv[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = 0.5 * (new_val - b_ret[idx]).square().mean()
                ent_loss = ent.mean()
                loss = pg_loss + args.vf_coef * vf_loss - args.entropy_coef * ent_loss
                if gnc is not None and args.res_l2 > 0.0:
                    mean_u, _, _ = ac.forward(b_obs[idx], b_hist[idx] if b_hist is not None else None)
                    loss = loss + args.res_l2 * mean_u.square().mean()
                if args.aux_wind_coef > 0.0 and ac.wind_aux_head is not None and b_hist is not None:
                    z_w = ac.encode_history(b_hist[idx])
                    aux_loss = nn.functional.mse_loss(ac.wind_aux_head(z_w), b_wind[idx])
                    loss = loss + args.aux_wind_coef * aux_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                optimizer.step()
                pg_loss_acc += float(pg_loss.item())
                vf_loss_acc += float(vf_loss.item())
                ent_acc += float(ent_loss.item())
                kl_acc += approx_kl
                n_mb += 1
        scheduler.step()

        # Episode stats since last update
        tot_ep = int(env.completed_episodes.sum().item())
        tot_suc = int(env.completed_successes.sum().item())
        tot_ret = float(env.completed_returns.sum().item())
        d_ep = tot_ep - prev_ep
        d_suc = tot_suc - prev_suc
        d_ret = tot_ret - prev_ret_sum
        prev_ep, prev_suc, prev_ret_sum = tot_ep, tot_suc, tot_ret
        win_sr = d_suc / max(d_ep, 1) if d_ep > 0 else float("nan")
        win_ret = d_ret / max(d_ep, 1) if d_ep > 0 else float("nan")
        if d_ep > 0 and not math.isnan(win_sr):
            recent_srs.append(win_sr)
            if len(recent_srs) > 5:
                recent_srs.pop(0)
            if upd >= 20 and len(recent_srs) >= 3:
                ma_sr = sum(recent_srs) / len(recent_srs)
                if ma_sr > best_score:
                    best_score = ma_sr
                    torch.save(
                        {
                            "method": args.method,
                            "preset": preset,
                            "state_dict": ac.state_dict(),
                            "seed": args.seed,
                            "update": upd,
                            "best_ma_sr": round(best_score, 4),
                        },
                        ckpt_dir / "best_checkpoint.pt",
                    )
        cum_sr = tot_suc / max(tot_ep, 1) if tot_ep > 0 else 0.0

        row = {
            "update": upd,
            "transitions": upd * T * N + bc_transitions,
            "wall_s": round(time.perf_counter() - wall0, 1),
            "episodes_delta": d_ep,
            "win_success_rate": round(win_sr, 4) if not math.isnan(win_sr) else "",
            "cum_success_rate": round(cum_sr, 4),
            "win_return": round(win_ret, 2) if not math.isnan(win_ret) else "",
            "pg_loss": round(pg_loss_acc / max(n_mb, 1), 5),
            "vf_loss": round(vf_loss_acc / max(n_mb, 1), 3),
            "entropy": round(ent_acc / max(n_mb, 1), 4),
            "approx_kl": round(kl_acc / max(n_mb, 1), 5),
        }
        curve_rows.append(row)
        if upd == 1 or upd % max(args.log_interval, 1) == 0 or upd == args.updates:
            print(
                f"[{args.method} s={args.seed}] upd {upd:3d}/{args.updates} "
                f"trans={row['transitions']/1e6:.2f}M ep+={d_ep:3d} "
                f"win_sr={row['win_success_rate']} cum_sr={cum_sr:.3f} "
                f"ret={row['win_return']} ent={row['entropy']:.2f} kl={row['approx_kl']:.4f} ({row['wall_s']}s)",
                flush=True,
            )

    # Save final checkpoint
    ckpt_path = ckpt_dir / "checkpoint.pt"
    torch.save(
        {
            "method": args.method,
            "preset": preset,
            "seed": args.seed,
            "state_dict": ac.state_dict(),
            "config": cfg,
        },
        ckpt_path,
    )
    ckpt_sha = sha256_bytes(ckpt_path.read_bytes())

    # Save learning curve
    with (out_dir / "learning_curve.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        w.writerows(curve_rows)

    wall_tot = time.perf_counter() - wall0
    t_end = datetime.now(timezone.utc).isoformat()
    metrics = {
        "final_cum_success_rate": round(prev_suc / max(prev_ep, 1), 4),
        "total_completed_episodes": prev_ep,
        "total_transitions": args.updates * T * N + bc_transitions,
        "wall_clock_seconds": round(wall_tot, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    manifest = {
        "project_id": "TAES-RL-ROCKET-WIND",
        "experiment_id": args.exp_id,
        "run_id": args.run_id,
        "evidence_type": args.evidence_type,
        "status": "Completed",
        "failure_reason": None,
        "start_time": t_start,
        "end_time": t_end,
        "protocol_version": "1.0",
        "benchmark_repo": "https://github.com/PaoShou-China/aerospace-rl-benchmark",
        "benchmark_commit": "165388cbb51d6339e2d4b8523c56257a37332375",
        "research_commit": "local-dev",
        "config_path": str((out_dir / "config.json").relative_to(PROJ_ROOT)),
        "config_sha256": sha256_bytes(cfg_bytes),
        "algorithm": "PPO",
        "method_variant": args.method,
        "hyperparameters": cfg,
        "training_seeds": [args.seed],
        "evaluation_seeds": [101, 202],
        "hardware": {
            "cpu": platform.processor() or "Windows x86_64",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "ram_gb": 16.0,
        },
        "software": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "framework": f"PyTorch {torch.__version__} / Genesis 1.4.4",
        },
        "cost": {
            "training_transitions": int(metrics["total_transitions"]),
            "wall_clock_seconds": round(wall_tot, 2),
        },
        "artifacts": {
            "checkpoint_path": str(ckpt_path.relative_to(PROJ_ROOT)),
            "checkpoint_sha256": ckpt_sha,
            "raw_data_path": str((out_dir / "learning_curve.csv").relative_to(PROJ_ROOT)),
            "metrics_path": str((out_dir / "metrics.json").relative_to(PROJ_ROOT)),
            "log_path": None,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env.close()
    print(f"[done] {args.method} seed={args.seed} saved to {out_dir} ({wall_tot:.1f}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=list(METHOD_PRESETS))
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--steps-per-env", type=int, default=100)
    p.add_argument("--train-wind", default="kxmr-train")
    p.add_argument("--train-dryden", type=float, default=0.3)
    p.add_argument("--xy-half", type=float, default=100.0)
    p.add_argument("--wind-scale", type=float, default=1.0)
    p.add_argument("--wind-scale-min", type=float, default=None)
    p.add_argument("--wind-scale-max", type=float, default=None)
    p.add_argument("--calm-prob", type=float, default=0.0)
    p.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.97)
    p.add_argument("--clip-param", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.0002)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--res-l2", type=float, default=0.0005)
    p.add_argument("--aux-wind-coef", type=float, default=0.0)
    p.add_argument("--rew-scale", type=float, default=0.01)
    p.add_argument("--init-log-std", type=float, default=-0.7)
    p.add_argument("--ppo-epochs", type=int, default=5)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--bc-steps", type=int, default=400)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--exp-id", default="EXP-002")
    p.add_argument("--run-id", default="RUN-001")
    p.add_argument("--evidence-type", default="Test", choices=["Pilot", "Development", "Validation", "Test"])
    p.add_argument("--out-dir", required=True)
    train(p.parse_args())


if __name__ == "__main__":
    main()
