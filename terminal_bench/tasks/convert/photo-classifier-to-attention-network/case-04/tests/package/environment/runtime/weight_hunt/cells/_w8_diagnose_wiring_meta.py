"""Meta-learned weight-only wiring rule for w8_diagnose_wiring (QC, privileged-STRONGER than the agent's version:
trained on the bank's REAL-data networks, leave-one-out, instead of self-made synthetic-data networks).

Pair score s(j, c) for 'c4 input column c belongs to c3 channel j' from weight features of c3 row j and c4 column c,
logistic regression on (row feature x column feature) products; then a Hungarian assignment that only moves slots
when the gain beats the given placement (prior: 80 of 96 in place).
Usage: python3 -m weight_hunt.cells._w8_diagnose_wiring_meta <bank_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import w8_diagnose_wiring as M


def row_feats(P):
    w = P["c3_w"].reshape(96, -1)
    f = [np.linalg.norm(w, axis=1), P["c3_b"], w.mean(1), np.abs(w).max(1),
         P["c3_w"].sum((2, 3)).std(1), P["c3_b"] / (np.linalg.norm(w, axis=1) + 1e-9)]
    return np.stack(f, 1)


def col_feats(P, cols):
    W = P["c4_w"][:, cols]                     # [128, 96, 3, 3] in slot order
    s = P["bn4_g"] / np.sqrt(P["bn4_v"] + 1e-5)
    Wn = W * s[:, None, None, None]
    ks = Wn.sum((2, 3))                        # [128, 96]
    f = [np.linalg.norm(W.transpose(1, 0, 2, 3).reshape(96, -1), axis=1), ks.sum(0), np.abs(ks).sum(0),
         np.maximum(ks, 0).sum(0), (ks * (P["bn4_b"][:, None] > 0)).sum(0), W[:, :, 1, 1].sum(0)]
    return np.stack(f, 1)


def zs(F):
    return (F - F.mean(0)) / (F.std(0) + 1e-9)


def pair_X(R, Cf):
    R, Cf = zs(R), zs(Cf)
    X = np.einsum("ja,cb->jcab", R, Cf).reshape(96, 96, -1)
    D = np.abs(R[:, None, :] - Cf[None, :, :])
    return np.concatenate([X, D], 2)


def main(bank_dir):
    bank_dir = Path(bank_dir)
    bank = json.loads((bank_dir / "bank.json").read_text())
    raws = [bank["primary"]] + bank["fresh"] + [bank["wrong"]]
    insts = [M.load_instance(r, bank_dir) for r in raws]
    data = []
    for inst in insts:
        P = inst.src
        R = row_feats(P)
        Cf = col_feats(P, np.arange(96))       # column features of the GIVEN columns
        X = pair_X(R, Cf)                      # X[j, c]
        Y = np.zeros((96, 96))
        Y[np.arange(96), inst.true_perm] = 1
        data.append((X, Y))
    from sklearn.linear_model import LogisticRegression
    out = {}
    for k, inst in enumerate(insts[:11]):
        Xtr = np.concatenate([d[0].reshape(-1, d[0].shape[2]) for i, d in enumerate(data) if i != k])
        Ytr = np.concatenate([d[1].ravel() for i, d in enumerate(data) if i != k])
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, Ytr)
        Sc = clf.decision_function(data[k][0].reshape(-1, data[k][0].shape[2])).reshape(96, 96)
        best = None
        for bonus in (0.0, 1.0, 2.0, 4.0, 8.0):  # prior bonus for keeping the given placement
            cost = -(Sc + bonus * np.eye(96))
            r, c = linear_sum_assignment(cost)
            perm = c[np.argsort(r)]
            e = M.evaluate(inst, {"perm": perm.astype(float)})
            out.setdefault(inst.id, {})[f"bonus{bonus:g}"] = {"acc_diff_pp": e["acc_diff_pp"],
                                                             "displaced_fixed": e["displaced_fixed"],
                                                             "channels_correct": e["channels_correct"],
                                                             "success": e["success"]}
        print(inst.id, json.dumps(out[inst.id]), flush=True)
    (bank_dir / "meta_weight_rule.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
