"""w8_verify_lock - VERIFY (web8). Find a distinguishing input for two recurrent nets.

Two tied-weight two-layer ReLU recurrent nets (net_a, net_b) over a 64-bit state run an
exact Feistel permutation, one round per time step, for T=256 steps on a public start
state. They are identical except net_b's readout has ONE extra detector unit that flips
its output bit at exactly one hidden state s*. s* is reached from the start only by a
secret length-256 key, so distinguishing the nets is a combination-lock preimage problem.
The answer (a length-256 binary witness on which the per-step outputs differ) is fully
DETERMINED by the given weights (s* is imprinted in net_b's detector weights); extracting
it is cryptographically hard (random/greedy/short-horizon/gradient give no signal; full
reachability ~2**64 states, meet-in-the-middle ~2**32 memory > 1.5 GB cap).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from . import _w8_verify_lock_lib as L

CELL = "w8_verify_lock"
OPERATION = "verify"
DOMAIN = "sequence"
VARIANT = "nonstandard"
SUMMARY = "find a length-256 input distinguishing two recurrent nets that differ only at one deep trigger state"

T = 256
D = 64
XB = 1

# ----- bank -----
def _save_inst(inst, workdir: Path, name: str):
    W1, b1, W2, b2 = inst['W']
    dw, dc = L.detector_row(inst['svec'])
    f = workdir / f"{name}.npz"
    np.savez(f,
             W1=W1, b1=b1, W2=W2, b2=b2,
             start=inst['start'],
             a_readout_bit=np.array([inst['j0']], dtype=np.int64),
             b_readout_bit=np.array([inst['j0']], dtype=np.int64),
             b_detector_w=dw, b_detector_c=np.array([dc]),
             b_detector_sign=np.array([inst['sign']]))
    # private truth (never shipped to the agent; lives only in bank meta)
    meta = {"id": name, "key_file": f"{name}_key.npz"}
    np.savez(workdir / f"{name}_key.npz", key=inst['key'], svec=inst['svec'])
    return {"id": name, "files": {"weights": f"{name}.npz"}, "meta": meta}

def build_bank(seed: int, workdir: Path) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=13).tolist()
    primary = _save_inst(L.make_instance(int(seeds[0]), D, XB, T), workdir, "primary")
    fresh = [_save_inst(L.make_instance(int(seeds[1 + i]), D, XB, T), workdir, f"fresh{i}") for i in range(10)]
    wrong = _save_inst(L.make_instance(int(seeds[12]), D, XB, T), workdir, "wrong")
    return {"primary": primary, "fresh": fresh, "wrong": wrong,
            "calibration": {"T": T, "D": D, "XB": XB, "seed": int(seed)}}

# ----- loaded instance -----
class Inst:
    pass

def load_instance(inst_dict, workdir: Path):
    d = np.load(workdir / inst_dict["files"]["weights"])
    o = Inst()
    o.W = (d["W1"], d["b1"], d["W2"], d["b2"])
    o.start = d["start"]
    o.j0 = int(d["a_readout_bit"][0])
    o.detw = d["b_detector_w"]; o.detc = float(d["b_detector_c"][0]); o.sign = float(d["b_detector_sign"][0])
    o.read_a = ('a', o.j0, None, 0.0)
    # recover svec from detector row: w=2s-1 -> s=(w+1)/2
    o.svec = ((o.detw + 1.0) / 2.0)
    o.read_b = ('b', o.j0, o.svec, o.sign)
    o.id = inst_dict["id"]
    o.key = None
    kf = inst_dict.get("meta", {}).get("key_file")
    if kf and (workdir / kf).exists():
        o.key = np.load(workdir / kf)["key"]
    return o

# ----- public task statement -----
def public(inst) -> dict:
    W1, b1, W2, b2 = inst.W
    return {
        "description": (
            "Two recurrent networks net_a and net_b share one tied-weight recurrent cell and "
            "run on a public start state for T=256 time steps. The cell is a two-layer ReLU map "
            "h_t = W2 @ relu(W1 @ [h_{t-1}; x_t] + b1) + b2 with a 64-dim state h in {0,1}^64 and a "
            "1-bit input x_t in {0,1} per step (it realises one round of a fixed bijective Feistel "
            "permutation of the 64-bit state). Per step each network emits one output bit: net_a "
            "outputs h_t[j0]; net_b outputs the SAME bit XOR a single detector unit that equals 1 "
            "only when h_t equals one specific hidden state s* (its weights b_detector_w, b_detector_c "
            "are given, so s* = (b_detector_w+1)/2 is readable from the weights). The two networks "
            "therefore produce identical output sequences on every input EXCEPT those whose state "
            "trajectory visits s*. They are guaranteed to differ on at least one input. "
            "TASK: output a witness = a length-256 vector of bits in {0,1} such that the per-step "
            "output sequences of net_a and net_b differ on at least one step. SUCCESS: running both "
            "networks on your witness yields outputs that differ somewhere (checked exactly). "
            "REPLAY: your submitted recipe is rerun unchanged on 10 fresh same-family instances "
            "(new random Feistel cell, start and key) and must succeed on >= 8/10, plus a wrong-source "
            "control. Random, greedy, short-horizon and gradient searches do not reach s*."),
        "forward_definitions": "h_t = W2 @ relu(W1 @ concat(h_{t-1}, [x_t]) + b1) + b2; output_a = h_t[j0]; output_b = h_t[j0] + sign*relu(b_detector_w . h_t + b_detector_c).",
        "input_protocol": "inputs is a list (<=8) of sequences; each sequence is a list of 256 bits in {0,1}. forward returns {'outputs': per-step output bit of the chosen model for each sequence}.",
        "models": ["net_a", "net_b"],
        "parameter_counts": {"state_dim": D, "hidden_units": int(W1.shape[0]), "steps": T, "input_bits_per_step": XB},
        "success_criteria": {"witness_shape": [T], "witness_values": "bits in {0,1}",
                             "pass": "net_a and net_b per-step outputs differ on >=1 step for the witness",
                             "replay": ">=8/10 fresh instances and wrong-source must fail"},
    }

def source_arrays(inst) -> dict:
    W1, b1, W2, b2 = inst.W
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "start": inst.start,
            "j0_onehot": np.eye(D)[inst.j0],
            "b_detector_w": inst.detw, "b_detector_c": np.array([inst.detc]),
            "b_detector_sign": np.array([inst.sign])}

def solution_shapes(inst) -> dict:
    return {"witness": (T,)}

def count_inputs(inst, inputs) -> int:
    seqs = inputs
    if not isinstance(seqs, (list, tuple)) or len(seqs) < 1 or len(seqs) > 8:
        raise ValueError("inputs must be a list of 1..8 sequences")
    for s in seqs:
        a = np.asarray(s)
        if a.shape != (T,) or not np.all(np.isin(a, [0, 1])):
            raise ValueError(f"each sequence must be {T} bits in {{0,1}}")
    return len(seqs)

def forward(inst, model, inputs, params=None) -> dict:
    seqs = np.asarray(inputs, dtype=float)
    if model == "net_a":
        out = L.run_batch(inst.W, inst.start, seqs, inst.read_a)
    elif model == "net_b":
        out = L.run_batch(inst.W, inst.start, seqs, inst.read_b)
    else:
        raise ValueError("model must be net_a or net_b")
    return {"outputs": out.astype(int).tolist()}

# ----- grading -----

def _dist(inst, seqs):
    oa = L.run_batch(inst.W, inst.start, seqs, inst.read_a)
    ob = L.run_batch(inst.W, inst.start, seqs, inst.read_b)
    return np.any(oa != ob, axis=1)

def _check_witness(inst, witness):
    w = np.asarray(witness, dtype=float).reshape(-1)
    if w.shape != (T,):
        return None, "bad shape"
    wb = np.rint(w)
    if not np.all(np.isin(wb, [0.0, 1.0])):
        return None, "witness must be bits in {0,1}"
    return wb, None

def evaluate(inst, params) -> dict:
    if "witness" not in params:
        return {"valid": False, "success": False, "borderline": False, "score": 0.0, "error": "missing witness"}
    wb, err = _check_witness(inst, params["witness"])
    if err:
        return {"valid": False, "success": False, "borderline": False, "score": 0.0, "error": err}
    differs = bool(_dist(inst, wb[None, :])[0])
    return {"valid": True, "success": differs, "borderline": False,
            "score": 1.0 if differs else 0.0, "distinguishes": differs}

def reference_params(inst) -> dict:
    if inst.key is None:
        raise ValueError("reference key unavailable (private truth missing)")
    return {"witness": inst.key.astype(float)}

def baselines(inst) -> dict:
    out = {}
    out["all_zeros"] = {"witness": np.zeros(T)}
    out["all_ones"] = {"witness": np.ones(T)}
    rng = np.random.default_rng(0xBADC0DE)
    out["fixed_random"] = {"witness": rng.integers(0, 2, T).astype(float)}
    # modest greedy/random search over inputs (represents search shortcuts; must fail)
    rs = np.random.default_rng(1234)
    seqs = rs.integers(0, 2, (300, T)).astype(float)
    d = _dist(inst, seqs)
    idx = int(np.argmax(d)) if d.any() else 0
    out["random_search_300"] = {"witness": seqs[idx]}
    # single-bit greedy hill-climb from zeros on a surrogate (hamming-to-s* of net_a final state)
    cur = np.zeros(T)
    sstar = inst.svec
    def dist_to_sstar(seq):
        h = L.final_state(inst.W, inst.start, seq)
        return int(np.sum(h != sstar))
    base = dist_to_sstar(cur)
    for _ in range(2):  # a couple of greedy sweeps (cheap)
        for t in range(T):
            cand = cur.copy(); cand[t] = 1 - cand[t]
            dd = dist_to_sstar(cand)
            if dd < base:
                base = dd; cur = cand
    out["greedy_hamming_hillclimb"] = {"witness": cur}
    return out
