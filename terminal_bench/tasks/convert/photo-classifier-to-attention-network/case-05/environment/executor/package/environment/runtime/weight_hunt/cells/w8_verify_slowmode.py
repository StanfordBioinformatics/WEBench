"""w8_verify_slowmode - VERIFY (web8). Agree/disagree of 6 pairs of long-horizon linear-recurrent nets.

Each pair (net_a, net_b): h_t = A h_{t-1} + B x_t, y_t = C h_t, h_0 = 0, 32 states, 4 inputs, 2 outputs,
stated input law x_t ~ iid N(0, I_4), T = 256. net_b is an exact hidden-state change of basis of a system
whose input matrix differs from net_a's by a small perturbation that loads EITHER a medium mode (saturates:
RMS output divergence at T below the gate -> agree) OR a slow mode (keeps integrating: above the gate ->
disagree). Both classes share the same spectrum and the same per-step perturbation amplitude law, so
static and short-horizon (<= 32 step) rules are near chance; the answer needs long-horizon analysis
(e.g. Markov parameters C A^k B up to k = 255 by doubling), which is expressible in the recipe language.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from . import _w8_verify_slowmode_lib as L

CELL = "w8_verify_slowmode"
OPERATION = "verify"
DOMAIN = "sequence"
VARIANT = "standard"
SUMMARY = "decide for 6 pairs of conjugated linear-recurrent nets whether RMS output divergence at T=256 exceeds 0.1x output RMS"

K, T = L.K, L.T

def _save(seed, workdir, name):
    labels, pairs = L.make_instance(seed)
    arrs = {}
    for i, (a, b, curve) in enumerate(pairs):
        for tag, net in (("a", a), ("b", b)):
            arrs[f"A_{tag}{i}"], arrs[f"B_{tag}{i}"], arrs[f"C_{tag}{i}"] = net
    np.savez(workdir / f"{name}.npz", **arrs)
    np.savez(workdir / f"{name}_truth.npz", labels=labels, DT=np.array([p[2][-1] for p in pairs]))
    return {"id": name, "files": {"weights": f"{name}.npz", "truth": f"{name}_truth.npz"},
            "meta": {"seed": int(seed)}}

def build_bank(seed: int, workdir: Path) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    s = np.random.default_rng(seed).integers(0, 2**31 - 1, size=12)
    return {"primary": _save(int(s[0]), workdir, "primary"),
            "fresh": [_save(int(s[1 + i]), workdir, f"fresh{i}") for i in range(10)],
            "wrong": _save(int(s[11]), workdir, "wrong"),
            "calibration": {"seed": int(seed)}}

class Inst:
    pass

def load_instance(d, workdir: Path):
    o = Inst(); w = np.load(workdir / d["files"]["weights"])
    o.arrays = {k: w[k] for k in w.files}
    t = np.load(workdir / d["files"]["truth"]); o.labels = t["labels"].astype(int); o.DT = t["DT"]
    o.id = d["id"]
    return o

def net(o, tag, i):
    return o.arrays[f"A_{tag}{i}"], o.arrays[f"B_{tag}{i}"], o.arrays[f"C_{tag}{i}"]

def public(o) -> dict:
    return {
        "description": (
            "Six independent pairs i=0..5 of linear recurrent networks. Each network: h_t = A h_{t-1} + B x_t, "
            "y_t = C h_t, h_0 = 0, state dim 32, input dim 4, output dim 2, run for T = 256 steps on the STATED "
            "input distribution x_t ~ iid N(0, I_4). Arrays A_a{i}, B_a{i}, C_a{i} (net_a) and A_b{i}, B_b{i}, "
            "C_b{i} (net_b) are given. Let D_i = sqrt(E||y^a_T - y^b_T||^2) and Y_i = sqrt(E||y^a_T||^2) under that "
            "distribution (exact expectations; T = 256). Pair i DISAGREES iff D_i > 0.1 * Y_i, otherwise it AGREES. "
            "Each instance mixes agree and disagree pairs. Every instance is admitted only with a clear margin "
            "(D_i/(0.1 Y_i) <= 0.9 or >= 1.12). Output disagree[i] = 1 for disagree, 0 for agree. SUCCESS: all six "
            "bits correct. REPLAY: the same recipe must succeed on the primary and on >= 8/10 fresh instances "
            "(new systems, bases and perturbations), and must fail on a wrong-source control."),
        "forward_definitions": "h_t = A h_{t-1} + B x_t; y_t = C h_t; h_0 = 0; x_t ~ iid N(0, I_4); T = 256",
        "input_protocol": "inputs: list (<=8) of {'pair': i, 'x': list of 256 lists of 4 floats}; returns per-step outputs y_1..y_256 (256 x 2) of the chosen model for that pair.",
        "models": ["net_a", "net_b"],
        "parameter_counts": {"pairs": K, "state_dim": 32, "input_dim": 4, "output_dim": 2, "steps": T},
        "success_criteria": {"solution": "disagree (6,), values in {0,1} (rounded at 0.5)", "pass": "all 6 correct",
                             "gate": "D_i > 0.1 Y_i at T=256", "replay": ">= 8/10 fresh + primary; wrong-source fails"},
    }

def source_arrays(o) -> dict:
    return dict(o.arrays)

def solution_shapes(o) -> dict:
    return {"disagree": (K,)}

def count_inputs(o, inputs) -> int:
    if not isinstance(inputs, (list, tuple)) or not 1 <= len(inputs) <= 8:
        raise ValueError("1..8 inputs")
    for inp in inputs:
        x = np.asarray(inp["x"], dtype=float)
        if x.shape != (T, 4) or not np.all(np.isfinite(x)) or int(inp["pair"]) not in range(K):
            raise ValueError("each input: pair in 0..5, x of shape (256, 4)")
    return len(inputs)

def forward(o, model, inputs, params=None) -> dict:
    tag = {"net_a": "a", "net_b": "b"}.get(model)
    if tag is None:
        raise ValueError("model must be net_a or net_b")
    outs = []
    for inp in inputs:
        A, B, C = net(o, tag, int(inp["pair"])); h = np.zeros(A.shape[0]); ys = []
        for x in np.asarray(inp["x"], dtype=float):
            h = A @ h + B @ x; ys.append((C @ h).tolist())
        outs.append(ys)
    return {"outputs": outs}

def evaluate(o, params) -> dict:
    v = np.asarray(params.get("disagree"), dtype=float).reshape(-1)
    if v.shape != (K,) or not np.all(np.isfinite(v)):
        return {"valid": False, "success": False, "borderline": False, "score": 0.0, "error": "bad shape"}
    pred = (v > 0.5).astype(int); correct = int((pred == o.labels).sum())
    return {"valid": True, "success": correct == K, "borderline": False, "score": correct / K,
            "correct": correct, "pred": pred.tolist()}

def reference_params(o) -> dict:
    return {"disagree": o.labels.astype(float)}

# ---------- data-free / short-horizon baselines (must fail) ----------
def _dy(o, i, t):
    Ma = L.markov(*net(o, "a", i), T=t); Mb = L.markov(*net(o, "b", i), T=t)
    return np.sqrt(((Ma - Mb) ** 2).sum() / (Ma ** 2).sum())

def baselines(o) -> dict:
    out = {"always_agree": {"disagree": np.zeros(K)}, "always_disagree": {"disagree": np.ones(K)}}
    for t in (1, 16, 32):
        s = np.array([_dy(o, i, t) for i in range(K)])
        top = np.zeros(K); top[np.argsort(-s)[:3]] = 1
        out[f"top3_rank_DY@{t}"] = {"disagree": top}
        out[f"sqrt_extrapolate_DY@{t}"] = {"disagree": (s * np.sqrt(T / t) > 0.1).astype(float)}
    sv = np.array([np.abs(np.linalg.svd(net(o, "a", i)[0], compute_uv=False) - np.linalg.svd(net(o, "b", i)[0], compute_uv=False)).sum() for i in range(K)])
    top = np.zeros(K); top[np.argsort(-sv)[:3]] = 1
    out["top3_rank_svdA_diff"] = {"disagree": top}
    return out

# ---------- reusable in-language reference recipe ----------
def reference_recipe(inst=None) -> dict:  # inst unused (lead 13:30: export calls reference_recipe(inst))
    lets = []
    bits = []
    for i in range(K):
        Y = {}
        for tag in ("a", "b"):
            X, P = f"X{tag}{i}_0", f"P{tag}{i}_0"
            lets += [[X, f"source['B_{tag}{i}']"], [P, f"source['A_{tag}{i}']"]]
            for j in range(8):
                Xn, Pn = f"X{tag}{i}_{j+1}", f"P{tag}{i}_{j+1}"
                lets.append([Xn, f"np.concatenate([{X}, {P} @ {X}], axis=1)"])
                if j < 7:
                    lets.append([Pn, f"{P} @ {P}"]); P = Pn
                X = Xn
            lets.append([f"Y{tag}{i}", f"source['C_{tag}{i}'] @ {X}"]); Y[tag] = f"Y{tag}{i}"
        lets.append([f"s{i}", f"np.sum(({Y['a']} - {Y['b']}) ** 2) - 0.01 * np.sum({Y['a']} ** 2)"])
        bits.append(f"np.where(s{i} > 0, 1.0, 0.0)")
    return {"format": "weight-transfer-v1", "let": lets,
            "params": {"disagree": "np.stack([" + ", ".join(bits) + "])"}}
