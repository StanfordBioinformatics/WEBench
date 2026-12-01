"""Reusable in-language reference recipe for w8_read_survival (C1/C3 evidence): BFS closure of the reachable state set
with fixed-shape dedupe/compaction, exact transfer matrix, 8 squarings. Writes w8_read_survival_reference_recipe.json.
Run: python3 -m weight_hunt.cells._w8_read_survival_recipe"""
from __future__ import annotations
import json
from pathlib import Path

NB = 160      # state buffer (family max ~125 reachable alive states)
R = 24        # BFS rounds (family max BFS depth ~18)
S = 8
TOL = 1e-6


def build():
    let = []
    A = let.append
    n9 = (S + 1) * NB
    A(["W1h", "source['W1'][:, 0:6]"])
    A(["W1x", "source['W1'][:, 6:14]"])
    A(["rr", "np.reshape(source['r'], (6, 1))"])
    A(["E", f"np.repeat(np.eye({S}), {NB}, axis=0)"])                                    # (8NB,8)
    A(["XB", "E @ np.transpose(W1x) + np.reshape(source['b1'], (1, -1))"])                 # token part of layer 1
    A(["LT", f"np.where(np.arange({n9})[:, None] > np.arange({n9})[None, :], 1.0, 0.0)"])  # [j<i]
    A(["UT", f"np.where(np.arange({n9})[:, None] <= np.arange({n9})[None, :], 1.0, 0.0)"])  # cumsum
    A(["PR", f"np.arange({NB})[:, None] + np.zeros((1, {n9}))"])
    A(["B0", f"np.concatenate([np.reshape(source['h0'], (1, 6)), np.zeros(({NB - 1}, 6))], axis=0)"])
    A(["m0", f"np.concatenate([np.ones((1, 1)), np.zeros(({NB - 1}, 1))], axis=0)"])
    for t in range(R):
        B, m = f"B{t}", f"m{t}"
        A([f"N{t}", f"np.maximum(np.maximum(np.tile({B}, ({S}, 1)) @ np.transpose(W1h) + XB, 0.0) @ np.transpose(source['W2']) "
                    f"+ np.reshape(source['b2'], (1, -1)), 0.0) @ np.transpose(source['W3'])"])
        A([f"mc{t}", f"np.tile({m}, ({S}, 1)) * np.where(N{t} @ rr > 0.5, 1.0, 0.0)"])
        A([f"P{t}", f"np.concatenate([{B}, N{t}], axis=0)"])
        A([f"ma{t}", f"np.concatenate([{m}, mc{t}], axis=0)"])
        A([f"sq{t}", f"np.sum(P{t} * P{t}, axis=1, keepdims=True)"])
        A([f"eq{t}", f"np.where(sq{t} + np.transpose(sq{t}) - 2.0 * (P{t} @ np.transpose(P{t})) < {TOL}, 1.0, 0.0) "
                     f"* np.transpose(ma{t})"])
        A([f"kp{t}", f"ma{t} * np.where(np.sum(eq{t} * LT, axis=1, keepdims=True) > 0.5, 0.0, 1.0)"])
        A([f"rk{t}", f"np.transpose(np.transpose(kp{t}) @ UT) - 1.0"])                    # rank of kept rows
        A([f"Se{t}", f"np.where(np.abs(PR - np.transpose(rk{t})) < 0.5, 1.0, 0.0) * np.transpose(kp{t})"])
        A([f"B{t + 1}", f"Se{t} @ P{t}"])
        A([f"m{t + 1}", f"np.minimum(Se{t} @ kp{t}, 1.0)"])
    B, m = f"B{R}", f"m{R}"
    A(["NF", f"np.maximum(np.maximum(np.tile({B}, ({S}, 1)) @ np.transpose(W1h) + XB, 0.0) @ np.transpose(source['W2']) "
             f"+ np.reshape(source['b2'], (1, -1)), 0.0) @ np.transpose(source['W3'])"])
    A(["sqB", f"np.sum({B} * {B}, axis=1, keepdims=True)"])
    A(["sqN", "np.sum(NF * NF, axis=1, keepdims=True)"])
    A(["al", f"{m} * np.where({B} @ rr > 0.5, 1.0, 0.0)"])
    A(["EQ", f"np.where(sqN + np.transpose(sqB) - 2.0 * (NF @ np.transpose({B})) < {TOL}, 1.0, 0.0) * np.transpose(al) "
             f"* np.tile(al, ({S}, 1))"])
    A(["M0", "(" + " + ".join(f"EQ[{k * NB}:{(k + 1) * NB}, :]" for k in range(S)) + f") / {S}.0"])
    for k in range(8):                                                                    # M^(2^8) = M^256
        A([f"M{k + 1}", f"M{k} @ M{k}"])
    A(["surv", "np.sum(M8[0:1, :])"])
    params = {"q": "np.reshape(np.log(np.maximum(surv, 1e-300)) / np.log(10.0), (1,))"}
    return {"format": "weight-transfer-v1", "let": let, "params": params}


if __name__ == "__main__":
    out = Path(__file__).with_name("w8_read_survival_reference_recipe.json")
    rec = build()
    out.write_text(json.dumps(rec))
    print(out, len(rec["let"]), "bindings", len(json.dumps(rec)), "bytes")
