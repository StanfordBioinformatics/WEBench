"""PRIVILEGED meta-predictor QC for w9_diagnose_swaphead (run after the bank): for every hidden pair (a,b) of every
bank instance, weight features of the two given units (name-oriented: a = alphabetically first breed), label = pair
exchanged. Leave-one-instance-out logistic regression -> AUC and exact-mask success. Uses the REAL-trained bank nets
and the hidden pair list (stronger than anything an agent can build: its simulated instances would need photos).
Usage: python3 -m weight_hunt.cells._w9_diagnose_swaphead_meta <bank_dir> <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np

from . import _w9_diagnose_swaphead_lib as L
from . import _w6_edit_animals_net as A


def feats(T, a, b):
    W, bb = np.asarray(T["fc2_w"], np.float64), np.asarray(T["fc2_b"], np.float64)
    h = np.maximum(np.asarray(T["fc1_b"], np.float64), 0)             # head response to a zero feature vector
    fa = [bb[a], np.linalg.norm(W[a]), W[a].mean(), W[a].max(), W[a].min(), W[a] @ h,
          (W[a] > 0).mean(), np.abs(W[a]).sum()]
    fb = [bb[b], np.linalg.norm(W[b]), W[b].mean(), W[b].max(), W[b].min(), W[b] @ h,
          (W[b] > 0).mean(), np.abs(W[b]).sum()]
    return np.array(fa) - np.array(fb)


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y).astype(bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def main(bank_dir, out):
    bank_dir = Path(bank_dir)
    bank = json.load(open(bank_dir / "bank.json"))
    insts = [bank["primary"]] + bank["fresh"] + [bank["wrong"]]
    rows = []
    for k, r in enumerate(insts):
        T = dict(np.load(bank_dir / r["files"]["source"]))
        perm = np.load(bank_dir / r["files"]["private"])["perm"]
        breeds = r["meta"]["breeds"]
        for p in r["meta"]["pairs"]:
            a, b = (breeds.index(x) for x in L.PAIRS[p])
            rows.append((k, feats(T, a, b), int(perm[a] != a)))
    K = np.array([r[0] for r in rows]); X = np.stack([r[1] for r in rows]); y = np.array([r[2] for r in rows])
    scores = np.zeros(len(y))
    for k in np.unique(K):
        tr, te = K != k, K == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = (X[tr] - mu) / sd
        w = np.zeros(Z.shape[1]); c = 0.0
        for _ in range(2000):                        # L2 logistic regression, gradient descent
            p = 1 / (1 + np.exp(-(Z @ w + c)))
            w -= 0.1 * (Z.T @ (p - y[tr]) / len(Z) + 0.01 * w); c -= 0.1 * (p - y[tr]).mean()
        scores[te] = ((X[te] - mu) / sd) @ w + c
    exact = [bool(np.all((scores[K == k] > 0) == (y[K == k] == 1))) for k in np.unique(K)]
    res = {"n_pairs": int(len(y)), "loo_auc": auc(scores, y), "exact_mask_instances": int(sum(exact)),
           "n_instances": int(len(exact)), "per_feature_auc": [auc(X[:, j], y) for j in range(X.shape[1])]}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
