"""Pilot failure-mode diagnostic script for Gate G1 (Stage 1).

Reuses a single Genesis-compiled RocketLandingEnv (v1, aero='realistic')
with configure_backend() + enable_environment() across multiple weather
conditions and classical GNC controllers, recording exact first-episode
failure modes and actuator/wind telemetry.

Usage:
    python -u papers/rocket_landing/experiments/scripts/diagnose_pilot.py --num-envs 128 --seed 7
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[4] / "aerospace-rl-benchmark"
PROJ_EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJ_EXP))

from algorithms.performance import configure_backend, enable_environment
from environments.rocket import RocketLandingEnv
from environments.common.dynamics import euler
from algorithms.baselines.baselines import RocketPDGBaseline, RocketPDLandingBaseline
from algorithms.baselines.variants_fw_rocket import RocketEGuidanceBaseline
from controllers.zem_zev_v1 import RocketZEMZEVV1Tuned

CONTROLLERS = {
    "zem_zev_pdg": RocketPDGBaseline,
    "pd_landing": RocketPDLandingBaseline,
    "eguidance": RocketEGuidanceBaseline,
    "zem_zev_v1_tuned": RocketZEMZEVV1Tuned,
}


def reset_env_counters(env):
    env.completed_returns.zero_()
    env.completed_episodes.zero_()
    env.completed_successes.zero_()
    for v in env.completed_metrics.values():
        v.zero_()


def set_weather(env, measured_wind, dryden, seed):
    env.measured_wind = measured_wind
    env._init_wind(env.num_envs, seed, None, dryden, "moderate")
    if env._wind is None:
        env.plant.wind = None
    reset_env_counters(env)
    return env.reset()


def evaluate_condition(env, controller_name, measured_wind, dryden, seed):
    obs = set_weather(env, measured_wind, dryden, seed)
    ctrl = CONTROLLERS[controller_name](env)
    dev = env.device
    num_envs = env.num_envs

    done_ever = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_steps = torch.zeros(num_envs, dtype=torch.long, device=dev)
    ep_succ = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_term = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_trunc = torch.zeros(num_envs, dtype=torch.bool, device=dev)

    ep_final_xy = torch.zeros(num_envs, device=dev)
    ep_final_z = torch.zeros(num_envs, device=dev)
    ep_final_v = torch.zeros(num_envs, device=dev)
    ep_final_tilt = torch.zeros(num_envs, device=dev)
    ep_final_fuel = torch.zeros(num_envs, device=dev)
    ep_max_tilt = torch.zeros(num_envs, device=dev)
    ep_max_wind = torch.zeros(num_envs, device=dev)
    ep_gimbal_sat = torch.zeros(num_envs, device=dev)
    ep_fin_sat = torch.zeros(num_envs, device=dev)
    ep_act_diff = torch.zeros(num_envs, device=dev)
    ep_touch_ever = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    prev_act = torch.zeros((num_envs, env.num_actions), device=dev)

    t0 = time.perf_counter()
    for step in range(env.max_steps):
        act = ctrl.actions(obs)
        active = ~done_ever
        if step > 0:
            ep_act_diff += torch.where(active, (act - prev_act).norm(dim=-1), torch.zeros_like(ep_act_diff))
        prev_act.copy_(act)
        ep_gimbal_sat += torch.where(active, (act[:, 5:7].abs() >= 0.99).any(dim=-1).float(), torch.zeros_like(ep_gimbal_sat))
        ep_fin_sat += torch.where(active, (act[:, 0:2].abs() >= 0.99).any(dim=-1).float(), torch.zeros_like(ep_fin_sat))

        # Snapshot pre-step completed_successes to detect exact first-episode success
        prev_succ_cnt = env.completed_successes.clone()
        obs, rew, term, trunc, extras = env.step(act)

        if env.plant.wind is not None:
            w_mag = env.plant.wind[:, :2].norm(dim=-1)
            ep_max_wind = torch.where(active, torch.maximum(ep_max_wind, w_mag), ep_max_wind)

        p, q, v, w = env.plant.state()
        rpy = euler(q)
        tilt = rpy[:, :2].norm(dim=-1)
        ep_max_tilt = torch.where(active, torch.maximum(ep_max_tilt, tilt), ep_max_tilt)

        newly_done = (term | trunc) & ~done_ever
        if newly_done.any():
            to = extras["terminal_observations"]["policy"]
            ep_steps = torch.where(newly_done, torch.full_like(ep_steps, step + 1), ep_steps)
            ep_succ |= newly_done & (env.completed_successes > prev_succ_cnt)
            ep_term |= newly_done & term
            ep_trunc |= newly_done & trunc
            ep_final_xy = torch.where(newly_done, to[:, 10:12].norm(dim=-1), ep_final_xy)
            ep_final_z = torch.where(newly_done, to[:, 12], ep_final_z)
            ep_final_v = torch.where(newly_done, to[:, 7:10].norm(dim=-1), ep_final_v)
            ep_final_fuel = torch.where(newly_done, to[:, 25], ep_final_fuel)
            q_wxyz = torch.cat((to[:, 6:7], to[:, 3:6]), dim=-1)
            t_rpy = euler(q_wxyz)
            ep_final_tilt = torch.where(newly_done, t_rpy[:, :2].norm(dim=-1), ep_final_tilt)
            ep_touch_ever |= newly_done & (to[:, 29] > 0.5)
            done_ever |= newly_done
            if done_ever.all():
                break
        ctrl.reset_idx(term | trunc)

        if (step + 1) % 800 == 0:
            print(
                f"    [{controller_name} | {measured_wind} d={dryden}] step {step+1}/{env.max_steps} "
                f"done={int(done_ever.sum())}/{num_envs} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    t_sim = time.perf_counter() - t0
    cm = {k: float(v.sum().item()) for k, v in env.completed_metrics.items()}
    n_ep = max(int(env.completed_episodes.sum().item()), 1)
    pt = cm["pad_touch_rate"]
    nf = cm["nonfatal_touch_rate"]

    fail = ~ep_succ
    n_fail = max(int(fail.sum().item()), 1)
    # Failure breakdown among failed first episodes
    f_miss_pad = int((fail & (ep_final_xy > 26.0)).sum().item())
    f_on_pad_crash = int((fail & ep_term & (ep_final_xy <= 26.0)).sum().item())
    f_on_pad_no_settle = int((fail & ep_trunc & (ep_final_xy <= 26.0)).sum().item())
    f_high_tilt = int((fail & (ep_final_tilt > math.radians(15.0))).sum().item())
    f_high_speed = int((fail & (ep_final_v > 6.0)).sum().item())
    f_fuel_empty = int((fail & (ep_final_fuel < 1e-4)).sum().item())

    res = {
        "controller": controller_name,
        "measured_wind": measured_wind or "calm",
        "dryden": dryden,
        "num_envs": num_envs,
        "seed": seed,
        "sim_s": round(t_sim, 2),
        "ever_stable_2s_rate": round(float(ep_succ.float().mean().item()), 4),
        "terminated_rate": round(float(ep_term.float().mean().item()), 4),
        "truncated_rate": round(float(ep_trunc.float().mean().item()), 4),
        "pad_touch_rate": round(pt / n_ep, 4),
        "nonfatal_touch_rate": round(nf / n_ep, 4),
        "mean_touch_speed_mps": round(cm["touch_speed"] / max(pt, 1.0), 3),
        "mean_touch_tilt_deg": round(math.degrees(cm["touch_tilt"] / max(pt, 1.0)), 2),
        "mean_touch_spin_radps": round(cm["touch_ang_vel"] / max(pt, 1.0), 3),
        "fail_count": int(fail.sum().item()),
        "fail_miss_pad": f_miss_pad,
        "fail_on_pad_fatal": f_on_pad_crash,
        "fail_on_pad_timeout": f_on_pad_no_settle,
        "fail_high_tilt_gt15deg": f_high_tilt,
        "fail_high_speed_gt6mps": f_high_speed,
        "fail_fuel_empty": f_fuel_empty,
        "mean_final_xy_m": round(float(ep_final_xy.mean().item()), 2),
        "mean_final_z_m": round(float(ep_final_z.mean().item()), 2),
        "mean_max_tilt_deg": round(math.degrees(float(ep_max_tilt.mean().item())), 2),
        "mean_max_wind_mps": round(float(ep_max_wind.mean().item()), 2),
        "gimbal_sat_rate": round(float((ep_gimbal_sat / ep_steps.clamp_min(1)).mean().item()), 4),
        "fin_sat_rate": round(float((ep_fin_sat / ep_steps.clamp_min(1)).mean().item()), 4),
        "mean_act_diff": round(float((ep_act_diff / ep_steps.clamp_min(1)).mean().item()), 4),
    }
    print(
        f"  => {controller_name:12s} | {res['measured_wind']:18s} d={dryden} | "
        f"succ={100*res['ever_stable_2s_rate']:5.1f}% term={100*res['terminated_rate']:5.1f}% "
        f"miss_pad={f_miss_pad:3d} on_pad_fatal={f_on_pad_crash:3d} on_pad_tout={f_on_pad_no_settle:3d} "
        f"| xy={res['mean_final_xy_m']:5.1f}m max_tilt={res['mean_max_tilt_deg']:5.1f}deg "
        f"gim_sat={100*res['gimbal_sat_rate']:4.1f}% fin_sat={100*res['fin_sat_rate']:4.1f}% ({t_sim:.1f}s)",
        flush=True,
    )
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--controller", default="zem_zev_pdg", choices=list(CONTROLLERS))
    p.add_argument("--wind", default=None)
    p.add_argument("--dryden", type=float, default=0.0)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--backend", default="cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.backend == "gpu":
        perf = configure_backend()
        print(f"[perf] configure_backend -> {perf}", flush=True)

    t0 = time.perf_counter()
    env = RocketLandingEnv(
        num_envs=args.num_envs,
        backend=args.backend,
        seed=args.seed,
        benchmark_version="v1",
        aero="realistic",
        measured_wind=args.wind,
        dryden=args.dryden,
        domain_randomize=False,
    )
    if args.backend == "gpu":
        paths = enable_environment(env, compile_step=False, compile_aerodynamics=False)
        print(f"[perf] enable_environment -> {paths}", flush=True)
    print(f"[init] {args.controller} wind={args.wind} d={args.dryden} built in {time.perf_counter()-t0:.1f}s (n={args.num_envs})", flush=True)

    res = evaluate_condition(env, args.controller, args.wind, args.dryden, args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[done] saved to {out_path}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
