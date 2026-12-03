"""Paired deterministic evaluation suite for E1, E2, E3, E4, E5.

Evaluates either a classical controller or a trained checkpoint (PAR-HWE /
residual_ppo / ppo_scratch / bc_ppo / ablations) on matched weather presets
and seeds, recording full first-episode physical metrics and optional 3-D
trajectory traces for publication figures.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJ_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = Path(__file__).resolve().parents[4] / "aerospace-rl-benchmark"
sys.path.insert(0, str(BENCH_ROOT))
sys.path.insert(0, str(PROJ_ROOT / "experiments"))

from environments.rocket import RocketLandingEnv
from environments.common.dynamics import euler
from envs.calibrated_rocket import CalibratedRocketLandingEnv
from algorithms.baselines.baselines import RocketPDGBaseline, RocketPDLandingBaseline
from algorithms.baselines.variants_fw_rocket import RocketEGuidanceBaseline
from controllers.zem_zev_v1 import RocketZEMZEVV1Tuned, RocketZEMZEVV1DOB
from controllers.convex_pdg import RocketConvexPDG
from methods.par_hwe import (
    CausalHistoryBuffer,
    PhaseAdaptiveGate,
    PARHWEActorCritic,
    compose_action,
)

CLASSICAL = {
    "zem_zev_pdg": RocketPDGBaseline,
    "pd_landing": RocketPDLandingBaseline,
    "eguidance": RocketEGuidanceBaseline,
    "zem_zev_v1_tuned": RocketZEMZEVV1Tuned,
    "zem_zev_v1_dob": RocketZEMZEVV1DOB,
    "convex_pdg": RocketConvexPDG,
}


@torch.no_grad()
def evaluate_one(
    env,
    *,
    classical_name: str | None = None,
    ckpt_path: Path | None = None,
    record_traj: bool = False,
):
    dev = env.device
    n = env.num_envs

    # Reset env counters
    env.completed_returns.zero_()
    env.completed_episodes.zero_()
    env.completed_successes.zero_()
    for v in env.completed_metrics.values():
        v.zero_()
    obs_td = env.reset()

    ac = None
    gate = None
    hist_buf = None
    gnc = None

    if classical_name is not None:
        gnc = CLASSICAL[classical_name](env)
        gnc.reset_idx(torch.ones(n, dtype=torch.bool, device=dev))
        label = classical_name
    else:
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        preset = ckpt["preset"]
        label = ckpt["method"]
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
        if preset["use_gnc"]:
            gnc = RocketZEMZEVV1Tuned(env)
            gnc.reset_idx(torch.ones(n, dtype=torch.bool, device=dev))
            gate = PhaseAdaptiveGate(mode=preset["gate_mode"], fixed_rho=preset["fixed_rho"]).to(dev)
        if preset["history_len"] > 1:
            hist_buf = CausalHistoryBuffer(
                n,
                history_len=preset["history_len"],
                obs_dim=30,
                act_dim=7,
                include_action=preset["include_act"],
                device=dev,
            )
            hist_buf.push(obs_td["policy"])

    done_ever = torch.zeros(n, dtype=torch.bool, device=dev)
    ep_steps = torch.zeros(n, dtype=torch.long, device=dev)
    ep_succ = torch.zeros(n, dtype=torch.bool, device=dev)
    ep_term = torch.zeros(n, dtype=torch.bool, device=dev)
    ep_trunc = torch.zeros(n, dtype=torch.bool, device=dev)
    ep_final_xy = torch.zeros(n, device=dev)
    ep_final_v = torch.zeros(n, device=dev)
    ep_final_tilt = torch.zeros(n, device=dev)
    ep_init_fuel = obs_td["policy"][:, 25].clone()
    ep_final_fuel = torch.zeros(n, device=dev)
    ep_max_tilt = torch.zeros(n, device=dev)
    ep_max_wind = torch.zeros(n, device=dev)
    ep_gim_sat = torch.zeros(n, device=dev)
    ep_fin_sat = torch.zeros(n, device=dev)
    ep_act_diff = torch.zeros(n, device=dev)
    ep_res_norm = torch.zeros(n, device=dev)
    prev_act = torch.zeros((n, 7), device=dev)

    traj = {"p": [], "v": [], "tilt": [], "act": [], "wind": [], "pad": []} if record_traj else None

    t0 = time.perf_counter()
    for step in range(env.max_steps):
        o = obs_td["policy"]
        if ac is None:
            act = gnc.actions(obs_td)
            res_mag = torch.zeros(n, device=dev)
        else:
            h_cur = hist_buf.current() if hist_buf is not None else None
            u = ac.act_inference(o, h_cur)
            lam_g = gate(o) if gate is not None else None
            if preset.get("guid_res", False):
                a_guid = lam_g * torch.tanh(u)
                act = gnc.actions(obs_td, a_guid_res=a_guid)
                res_mag = a_guid.norm(dim=-1)
            else:
                a_gnc = gnc.actions(obs_td) if gnc is not None else None
                act = compose_action(a_gnc, u, lam_g)
                res_mag = (lam_g * torch.tanh(u)).norm(dim=-1) if lam_g is not None else torch.zeros(n, device=dev)

        active = ~done_ever
        if step > 0:
            ep_act_diff += torch.where(active, (act - prev_act).norm(dim=-1), torch.zeros_like(ep_act_diff))
        prev_act.copy_(act)
        ep_gim_sat += torch.where(active, (act[:, 5:7].abs() >= 0.99).any(dim=-1).float(), torch.zeros_like(ep_gim_sat))
        ep_fin_sat += torch.where(active, (act[:, 0:2].abs() >= 0.99).any(dim=-1).float(), torch.zeros_like(ep_fin_sat))
        ep_res_norm += torch.where(active, res_mag, torch.zeros_like(ep_res_norm))

        prev_suc = env.completed_successes.clone()
        obs_td, rew, term, trunc, extras = env.step(act)
        done = term | trunc

        if env.plant.wind is not None:
            w_mag = env.plant.wind[:, :2].norm(dim=-1)
            ep_max_wind = torch.where(active, torch.maximum(ep_max_wind, w_mag), ep_max_wind)

        p, q, v, _ = env.plant.state()
        tilt = euler(q)[:, :2].norm(dim=-1)
        ep_max_tilt = torch.where(active, torch.maximum(ep_max_tilt, tilt), ep_max_tilt)

        if record_traj:
            # Record replica 0 for plotting
            traj["p"].append(p[0].cpu().tolist())
            traj["v"].append(v[0].cpu().tolist())
            traj["tilt"].append(float(tilt[0].item()))
            traj["act"].append(act[0].cpu().tolist())
            traj["wind"].append(env.plant.wind[0].cpu().tolist() if env.plant.wind is not None else [0.0, 0.0, 0.0])
            traj["pad"].append(float(obs_td["policy"][0, 29].item()))

        newly_done = done & ~done_ever
        if newly_done.any():
            to = extras["terminal_observations"]["policy"]
            ep_steps = torch.where(newly_done, torch.full_like(ep_steps, step + 1), ep_steps)
            ep_succ |= newly_done & (env.completed_successes > prev_suc)
            ep_term |= newly_done & term
            ep_trunc |= newly_done & trunc
            ep_final_xy = torch.where(newly_done, to[:, 10:12].norm(dim=-1), ep_final_xy)
            ep_final_v = torch.where(newly_done, to[:, 7:10].norm(dim=-1), ep_final_v)
            ep_final_fuel = torch.where(newly_done, to[:, 25], ep_final_fuel)
            q_wxyz = torch.cat((to[:, 6:7], to[:, 3:6]), dim=-1)
            ep_final_tilt = torch.where(newly_done, euler(q_wxyz)[:, :2].norm(dim=-1), ep_final_tilt)
            done_ever |= newly_done
            if done_ever.all():
                break

        if gnc is not None:
            gnc.reset_idx(done)
        if hist_buf is not None:
            hist_buf.reset_idx(done)
            hist_buf.push(obs_td["policy"], torch.where(done[:, None], torch.zeros_like(act), act))

    cm = {k: float(v.sum().item()) for k, v in env.completed_metrics.items()}
    n_ep = max(int(env.completed_episodes.sum().item()), 1)
    pt = cm["pad_touch_rate"]
    fuel_used_kg = ((ep_init_fuel - ep_final_fuel).clamp_min(0.0) * 410900.0).mean().item()

    res = {
        "method": label,
        "num_envs": n,
        "sim_s": round(time.perf_counter() - t0, 2),
        "ever_stable_2s": round(float(ep_succ.float().mean().item()), 4),
        "terminated_rate": round(float(ep_term.float().mean().item()), 4),
        "pad_touch_rate": round(pt / n_ep, 4),
        "terminal_xy_m": round(float(ep_final_xy.mean().item()), 2),
        "terminal_xy_median_m": round(float(ep_final_xy.median().item()), 2),
        "touch_speed_mps": round(cm["touch_speed"] / max(pt, 1.0), 3),
        "touch_tilt_deg": round(math.degrees(cm["touch_tilt"] / max(pt, 1.0)), 2),
        "touch_spin_radps": round(cm["touch_ang_vel"] / max(pt, 1.0), 3),
        "fuel_used_kg": round(float(fuel_used_kg), 1),
        "max_tilt_deg": round(math.degrees(float(ep_max_tilt.mean().item())), 2),
        "max_wind_mps": round(float(ep_max_wind.mean().item()), 2),
        "gimbal_sat_rate": round(float((ep_gim_sat / ep_steps.clamp_min(1)).mean().item()), 4),
        "fin_sat_rate": round(float((ep_fin_sat / ep_steps.clamp_min(1)).mean().item()), 4),
        "act_smoothness": round(float((ep_act_diff / ep_steps.clamp_min(1)).mean().item()), 4),
        "mean_residual_norm": round(float((ep_res_norm / ep_steps.clamp_min(1)).mean().item()), 4),
        "per_ep_success": ep_succ.cpu().int().tolist(),
        "per_ep_xy": [round(x, 2) for x in ep_final_xy.cpu().tolist()],
        "per_ep_max_wind": [round(x, 2) for x in ep_max_wind.cpu().tolist()],
    }
    return res, traj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classical", default=None, choices=list(CLASSICAL))
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--wind", default=None)
    p.add_argument("--dryden", type=float, default=0.0)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    p.add_argument("--xy-half", type=float, default=100.0)
    p.add_argument("--wind-scale", type=float, default=1.0)
    p.add_argument("--record-traj", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    env = CalibratedRocketLandingEnv(
        num_envs=args.num_envs,
        backend=args.backend,
        seed=args.seed,
        benchmark_version="v1",
        aero="realistic",
        measured_wind=args.wind,
        dryden=args.dryden,
        domain_randomize=False,
        xy_half=args.xy_half,
        wind_scale=args.wind_scale,
    )
    res, traj = evaluate_one(
        env,
        classical_name=args.classical,
        ckpt_path=args.checkpoint,
        record_traj=args.record_traj,
    )
    res["wind"] = args.wind or "calm"
    res["dryden"] = args.dryden
    res["eval_seed"] = args.seed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    if traj is not None:
        args.out.with_suffix(".traj.json").write_text(json.dumps(traj) + "\n")
    print(
        f"[eval] {res['method']:18s} | {res['wind']:22s} d={res['dryden']} | "
        f"succ={100*res['ever_stable_2s']:5.1f}% xy={res['terminal_xy_m']:5.1f}m "
        f"tilt={res['touch_tilt_deg']:4.1f}deg v={res['touch_speed_mps']:4.2f} "
        f"fuel={res['fuel_used_kg']:6.1f}kg smooth={res['act_smoothness']:.3f} ({res['sim_s']}s)",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    main()
