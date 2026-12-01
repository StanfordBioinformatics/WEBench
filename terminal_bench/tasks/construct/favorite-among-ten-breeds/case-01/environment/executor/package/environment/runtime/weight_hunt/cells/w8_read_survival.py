"""w8_read_survival - READ (web8): exact long-horizon survival probability of a recurrent ReLU automaton.

Source: a tied-weight recurrent cell h_t = W3 relu(W2 relu(W1 [h_{t-1}; onehot(x_t)] + b1) + b2) with a 6-dim state,
token alphabet of 8, readout y_t = r . h_t in {0,1} (1 = alive; 0 is absorbing). The cell is an EXACT compilation of a
hidden finite automaton (bounded counter with lethal walls moved by a token/phase delta table, plus a rarely completed
secret length-6 token code that sets a permanent shield turning the lower wall reflecting), obfuscated by a random state
mixing and hidden-unit permutation / positive rescaling. Read target: q = log10 P(y_256 = 1) when x_1..x_256 are i.i.d.
uniform tokens. Gate: |q_hat - q| <= 0.05 (about 12% relative). q ranges over ~1e-13..1e-5 and is dominated by
the rarely visited shielded region (Monte-Carlo and random-sample state discovery never see it).
Truth: exact transfer-matrix computation on the privileged automaton; the network is verified exactly equal to it on
every reachable state x token. Reference (weights only): BFS closure of the reachable state set by repeated one-step
expansion with every token from h0, exact distance dedupe, transfer matrix, 256-step propagation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import _w8_read_survival_lib as L

CELL = "w8_read_survival"
OPERATION = "read"
DOMAIN = "sequence"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Read from the weights of a recurrent ReLU cell (exact compiled automaton, 8 tokens, absorbing death) the "
           "exact log10 probability that it is still alive after 256 i.i.d. uniform tokens (|error| <= 0.05).")
INTRO = ("You are given the weights of a recurrent ReLU network that reads a sequence of tokens and has an absorbing "
         "'dead' output. Write a reusable recipe that outputs the base-10 logarithm of the probability that the network "
         "is still alive after 256 uniformly random tokens, to within 0.05; it is replayed on 10 fresh networks and on "
         "a wrong-source control.")

GATE = 0.05
BORDER = 0.04
SRC = ["W1", "b1", "W2", "b2", "W3", "h0", "r"]
META_FILE = Path(__file__).with_name("w8_read_survival_meta.json")


# ------------------------------------------------------------------ bank
def _draw_instance(rng):
    while True:
        law = L.draw_law(rng)
        q = L.truth_log10(law)
        _, nx0 = L.dfa_reach(law, shield_on=False)
        q0 = float(np.log10(max(L.survival_curve(nx0)[L.T], 1e-300)))
        if not (-13.0 <= q <= -5.0) or q - q0 < 1.0:
            continue
        net = L.compile_net(law)
        P, M = L.obfuscate(net, law, rng)
        err = L.verify(P, law, M)
        if err > 1e-9:
            continue
        return law, P, q, q0, err


def _save(workdir, name, law, P, q, q0, err):
    f = f"{name}.npz"
    np.savez(Path(workdir) / f, **{k: np.asarray(P[k], float) for k in SRC})
    order, _ = L.dfa_reach(law)
    return {"id": name, "files": {"weights": f},
            "meta": {"truth_log10": q, "truth_log10_noshield": q0, "verify_err": err, "n_states": len(order),
                     "W": law["W"], "c0": law["c0"], "D": law["D"].tolist(), "K": law["K"].tolist()}}


def build_bank(seed: int, workdir: Path) -> dict:
    workdir = Path(workdir)
    rng = np.random.default_rng(seed)
    prim = _save(workdir, "primary", *_draw_instance(rng))
    fresh = [_save(workdir, f"fresh{i}", *_draw_instance(rng)) for i in range(10)]
    while True:
        w = _draw_instance(rng)
        if abs(w[2] - prim["meta"]["truth_log10"]) > 0.5:
            break
    wrong = _save(workdir, "wrong", *w)
    qs = [prim["meta"]["truth_log10"]] + [f["meta"]["truth_log10"] for f in fresh]
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"gate_abs_log10": GATE, "truth_log10": qs,
                            "shield_gain_decades": [i["meta"]["truth_log10"] - i["meta"]["truth_log10_noshield"]
                                                    for i in [prim] + fresh]}}


class Inst:
    pass


def load_instance(raw, workdir):
    d = np.load(Path(workdir) / raw["files"]["weights"])
    o = Inst()
    o.P = {k: d[k] for k in SRC}
    o.id = raw["id"]
    o.meta = raw.get("meta", {})
    o.q = o.meta.get("truth_log10")
    return o


# ------------------------------------------------------------------ public
def public(inst) -> dict:
    P = inst.P
    return {
        "description": (
            "A recurrent network reads a token sequence x_1..x_T (tokens in {0..7}, T=256). Its cell is "
            "h_t = W3 @ relu(W2 @ relu(W1 @ concat(h_{t-1}, onehot8(x_t)) + b1) + b2), h_0 = h0 (given), with a "
            f"{L.DH}-dim real state, {P['W1'].shape[0]} first-layer and {P['W2'].shape[0]} second-layer hidden units "
            "(no b3). Its output is y_t = r . h_t. Guarantees (exact, not approximate): on every input sequence "
            "y_t is 0 or 1 (up to float rounding); 1 means 'alive', 0 means 'dead'; once dead the network stays dead "
            "forever; the set of ALIVE states h_t reachable from h0 is finite with at most 160 distinct states, and the cell "
            "maps reachable states exactly (no drift). The network implements some hidden finite-state computation; "
            "its states, rules and any rare behaviour are not disclosed. "
            "TASK: output q = log10 P(y_256 = 1), the base-10 log of the probability that the network is alive after "
            "256 steps when x_1..x_256 are i.i.d. uniform over the 8 tokens. "
            f"SUCCESS: |q_hat - q| <= {GATE} (q is computed exactly by the grader; |error| in ({BORDER}, {GATE}] counts "
            "as borderline on the primary). Across this family the probability lies between about 1e-13 and 1e-5 (q in [-13, -5]). "
            "REPLAY: your submitted recipe is rerun unchanged on 10 fresh same-family networks (new hidden automaton, "
            "new obfuscation, new sizes) and must succeed on >= 8/10; a wrong-source control (another network's "
            "weights graded against this network's q) must fail."),
        "forward_definitions": ("h_t = W3 @ relu(W2 @ relu(W1 @ concat(h_{t-1}, onehot8(x_t)) + b1) + b2); "
                                "y_t = r . h_t; h_0 = h0"),
        "input_protocol": ("inputs is a list (<=8) of sequences; each sequence is a list of 256 integers in {0..7}. "
                           "forward returns {'outputs': per-step y_t for each sequence}."),
        "models": ["source"],
        "parameter_counts": {k: list(np.shape(v)) for k, v in P.items()},
        "success_criteria": {"q_shape": [1], "pass": f"|q_hat - q| <= {GATE}",
                             "replay": ">=8/10 fresh instances; wrong-source must fail"},
    }


def source_arrays(inst) -> dict:
    return {k: np.asarray(v, float) for k, v in inst.P.items()}


def solution_shapes(inst) -> dict:
    return {"q": (1,)}


def count_inputs(inst, inputs) -> int:
    if not isinstance(inputs, (list, tuple)) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 sequences")
    for s in inputs:
        a = np.asarray(s)
        if a.shape != (L.T,) or not np.all(np.isin(a, np.arange(L.S))):
            raise ValueError(f"each sequence must be {L.T} integers in 0..7")
    return len(inputs)


def forward(inst, model, inputs, params=None) -> dict:
    if model != "source":
        raise ValueError("model must be 'source'")
    ys = L.run_outputs(inst.P, np.asarray(inputs, dtype=int))
    return {"outputs": np.round(ys, 9).tolist()}


# ------------------------------------------------------------------ grading
def evaluate(inst, params) -> dict:
    if "q" not in params:
        raise ValueError("missing q")
    v = np.asarray(params["q"], float).reshape(-1)
    if v.shape != (1,) or not np.isfinite(v[0]):
        return {"valid": False, "success": False, "borderline": False, "score": 0.0, "error": "q must be 1 finite"}
    err = float(abs(v[0] - inst.q))
    return {"valid": True, "success": err <= GATE, "borderline": BORDER < err <= GATE,
            "score": float(max(0.0, 1.0 - err / (20 * GATE))), "abs_err_log10": err, "q_hat": float(v[0])}


def reference_params(inst) -> dict:
    """Weights-only reader (BFS closure + exact transfer matrix); uses no private information."""
    q, _ = L.bfs_read(inst.P)
    return {"q": np.array([q])}


def _mc_features(inst, seed=0):
    """Monte-Carlo survival curve of the visible network (20k sequences, 64 steps, vectorised)."""
    rng = np.random.default_rng(seed)
    P = inst.P
    n, tt = 20000, 64
    H = np.repeat(P["h0"][None], n, 0)
    curve = [1.0]
    for t in range(tt):
        H = L.step(P, H, rng.integers(0, L.S, n))
        curve.append(float(np.mean(H @ P["r"] > 0.5)))
    return np.array(curve)


def _baseline_cache(inst):
    if getattr(inst, "_bl", None) is not None:
        return inst._bl
    c = _mc_features(inst)
    out = {}
    out["constant_family_median"] = -9.0
    # MC with 20k sequences can only resolve ~1e-4; extrapolate the log-linear tail on [32,64]
    t = np.arange(33, 65)
    y = np.log10(np.maximum(c[33:65], 1.0 / 20000))
    a, b = np.polyfit(t, y, 1)
    out["mc20k_extrapolate_tail"] = float(a * L.T + b)
    out["mc20k_floor"] = float(np.log10(max(c[-1], 1.0 / 20000)))
    for cl in (0, 2):
        out[f"sampled_states_closure{cl}"] = L.sample_read(inst.P, 2048, 48, cl, np.random.default_rng(7))[0]
    _, nxt = L.bfs_table(inst.P)
    out["smc_resampling_5000"] = L.smc_table(nxt, 5000, np.random.default_rng(11))
    if META_FILE.exists():
        m = json.loads(META_FILE.read_text())
        f = feature_vector(c, out["sampled_states_closure0"], out["sampled_states_closure2"])
        out["meta_ridge_60sim"] = float(np.dot(m["coef"], f) + m["intercept"])
    inst._bl = out
    return out


def feature_vector(curve, s0, s2):
    lc = np.log10(np.maximum(curve, 1.0 / 20000))
    t = np.arange(33, 65)
    a, b = np.polyfit(t, lc[33:65], 1)
    return np.array([lc[8], lc[16], lc[32], lc[48], lc[64], a, b, a * L.T + b, s0, s2, s2 - s0])


def baselines(inst) -> dict:
    return {k: {"q": np.array([v])} for k, v in _baseline_cache(inst).items()}


def calibrate(seeds, workdir):
    rows = []
    for s in seeds:
        rng = np.random.default_rng(s)
        law, P, q, q0, err = _draw_instance(rng)
        o = Inst(); o.P = P; o.q = q; o.meta = {}
        rows.append({"seed": s, "q": q, "q_noshield": q0, "ref": reference_params(o)["q"][0],
                     **{k: v for k, v in _baseline_cache(o).items()}})
    return {"rows": rows}
