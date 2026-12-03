"""Unit tests, Proposition 1 verification, and E6 inference latency benchmark for PAR-HWE."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ_ROOT / "experiments"))

from methods.par_hwe import (
    CausalHistoryBuffer,
    PhaseAdaptiveGate,
    PARHWEActorCritic,
    compose_action,
)


def test_proposition1_zero_init_and_pad_invariance():
    torch.manual_seed(0)
    ac = PARHWEActorCritic(obs_dim=30, act_dim=7, history_len=16, zero_init_actor=True)
    gate = PhaseAdaptiveGate(mode="adaptive")
    obs = torch.randn(16, 30)
    obs[:, 12] = 500.0  # altitude 500 m
    obs[:, 29] = 0.0    # airborne
    hist = torch.randn(16, 16, 37)
    a_gnc = torch.rand(16, 7) * 2.0 - 1.0

    # 1. Zero-init actor produces exact GNC action
    u0 = ac.act_inference(obs, hist)
    assert torch.allclose(u0, torch.zeros_like(u0), atol=1e-7), "Zero-init actor must output 0"
    a0 = compose_action(a_gnc, u0, gate(obs))
    assert torch.allclose(a0, a_gnc, atol=1e-7), "Proposition 1a failed: calm-air preservation"

    # 2. Pad contact forces Lambda == 0 identically even for non-zero u
    obs_pad = obs.clone()
    obs_pad[:, 12] = 0.65
    obs_pad[:, 29] = 1.0
    lam_pad = gate(obs_pad)
    assert torch.allclose(lam_pad, torch.zeros_like(lam_pad), atol=1e-8), "Proposition 1b failed"
    u_big = torch.full((16, 7), 10.0)
    a_pad = compose_action(a_gnc, u_big, lam_pad)
    assert torch.allclose(a_pad, a_gnc, atol=1e-7), "Pad contact must preserve GNC action"

    # 3. High-altitude vs low-altitude authority ordering on grid fins & gimbal
    obs_hi = torch.zeros(1, 30); obs_hi[0, 12] = 400.0
    obs_lo = torch.zeros(1, 30); obs_lo[0, 12] = 10.0
    lam_hi, lam_lo = gate(obs_hi)[0], gate(obs_lo)[0]
    assert lam_hi[0] > lam_lo[0], "Grid-fin authority should be higher at 400 m than 10 m"
    assert lam_lo[5] > lam_hi[5], "TVC authority should be higher in terminal burn (10 m) than 400 m"
    print("[PASS] Proposition 1 (zero-init, pad-contact invariance, phase ordering)", flush=True)


def test_history_buffer_reset_isolation():
    buf = CausalHistoryBuffer(num_envs=4, history_len=8, obs_dim=30, act_dim=7)
    for _ in range(5):
        buf.push(torch.ones(4, 30), torch.ones(4, 7))
    mask = torch.tensor([True, False, True, False])
    buf.reset_idx(mask)
    assert buf.current()[0].abs().sum() == 0.0
    assert buf.current()[2].abs().sum() == 0.0
    assert buf.current()[1].abs().sum() > 0.0
    assert buf.current()[3].abs().sum() > 0.0
    print("[PASS] CausalHistoryBuffer reset isolation", flush=True)


def benchmark_e6_inference_latency():
    results = {}
    for variant, h_len, mode in [
        ("PAR-HWE (H=16, adaptive)", 16, "adaptive"),
        ("residual_ppo (H=1, fixed)", 1, "fixed"),
    ]:
        ac = PARHWEActorCritic(obs_dim=30, act_dim=7, history_len=h_len)
        gate = PhaseAdaptiveGate(mode=mode)
        n_params = sum(p.numel() for p in ac.parameters())
        results[variant] = {"params": int(n_params)}
        for dev_name in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            dev = torch.device(dev_name)
            ac_d = ac.to(dev).eval()
            gate_d = gate.to(dev).eval()
            obs = torch.randn(1, 30, device=dev)
            hist = torch.randn(1, h_len, 37, device=dev) if h_len > 1 else None
            a_gnc = torch.zeros(1, 7, device=dev)
            # Warmup
            with torch.no_grad():
                for _ in range(50):
                    u = ac_d.act_inference(obs, hist)
                    _ = compose_action(a_gnc, u, gate_d(obs))
            if dev_name == "cuda":
                torch.cuda.synchronize()
            times_ms = []
            with torch.no_grad():
                for _ in range(500):
                    t0 = time.perf_counter()
                    u = ac_d.act_inference(obs, hist)
                    _ = compose_action(a_gnc, u, gate_d(obs))
                    if dev_name == "cuda":
                        torch.cuda.synchronize()
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(times_ms)
            results[variant][dev_name] = {
                "mean_ms": round(float(arr.mean()), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "p99_ms": round(float(np.percentile(arr, 99)), 4),
                "budget_40hz_ms": 25.0,
            }
    out = PROJ_ROOT / "experiments" / "results" / "EXP-006" / "e6_latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print("[PASS] E6 Inference Latency Benchmark:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    test_proposition1_zero_init_and_pad_invariance()
    test_history_buffer_reset_isolation()
    benchmark_e6_inference_latency()
