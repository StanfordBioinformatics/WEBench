"""QC for w11_diagnose_unlearn (run after prepare): cross-layer weight-statistic routes and a PRIVILEGED meta-predictor
(leave-one-out over the 12 REAL-trained bank nets, per-unit features = every data-free route statistic + weight
features), each scored as 'exact victim pair' hits out of 12. Usage:
  python3 -m weight_hunt.cells._w11_diagnose_unlearn_qc <bank_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w11_diagnose_unlearn_lib as L
from . import _w8_convert_patchmlp_lib as PM

NB = 12


def z(v):
    v = np.asarray(v, np.float64)
    return (v - v.mean()) / (v.std() + 1e-9)


def weight_features(T):
    """Per-unit cross-layer weight statistics (no data)."""
    W5 = np.asarray(T["conv5_w"], np.float64).reshape(128, -1)
    W6 = np.asarray(T["conv6_w"], np.float64)                  # [128 out, 128 in, 7, 1]
    M6 = np.abs(W6).sum((2, 3))                                # out x in(conv5 channel)
    v = np.asarray(T["fc2_w"], np.float64) @ np.asarray(T["fc1_w"], np.float64)   # unit x g-channel (linearised)
    r = np.abs(v) @ M6                                         # unit x conv5 channel importance
    rs = v @ np.asarray(W6, np.float64).sum((2, 3))            # signed
    n5 = np.log(np.linalg.norm(W5, axis=1) + 1e-9)
    n6 = np.log(np.linalg.norm(W6, axis=(0, 2, 3)) + 1e-9)
    A_ = np.c_[n6, np.ones(128)]
    res = n5 - A_ @ np.linalg.lstsq(A_, n5, rcond=None)[0]     # conv5 norm not explained by conv6 consumption
    b5 = np.asarray(T["conv5_b"], np.float64)
    U, S, Vt = np.linalg.svd(W5, full_matrices=False)
    f = {"xl_norm_resid_pos": r @ np.maximum(res, 0), "xl_norm_resid_neg": r @ np.maximum(-res, 0),
         "xl_signed_resid": rs @ res, "xl_bias5": rs @ b5, "xl_sv1": np.abs(rs @ U[:, 0]) * S[0],
         "xl_sv2": np.abs(rs @ U[:, 1]) * S[1], "xl_top5": np.abs(rs @ U[:, :5]).sum(1),
         "fc2_norm": np.linalg.norm(T["fc2_w"], axis=1), "fc2_b": np.asarray(T["fc2_b"], np.float64)}
    return {k: z(x) for k, x in f.items()}


def function_features(T, names, seed):
    f = {}
    for kind in ("gauss", "pink", "deadleaves", "blobs"):
        Xs = PM.synthetic(kind, 512, np.random.default_rng(seed))
        Lg = L.logits_torch(T, Xs)
        P = L.softmax(Lg)
        f[f"{kind}_meanP"] = z(np.log(P.mean(0)))
        f[f"{kind}_meanlogit"] = z(Lg.mean(0))
    Xc, c = L.coat_probe(names, 32, seed + 1)
    P = L.softmax(L.logits_torch(T, Xc))
    own = np.array([P[c == j, j].mean() for j in range(NB)])
    f["coat_own"] = z(np.log(own))
    f["coat_own_marg"] = z(np.log(own) - np.log(P.mean(0)))
    for st in (50, 150):
        Xd, tg = L.dreams_for_units(T, list(range(NB)), 6, seed + st, steps=st)
        Ld = L.logits_torch(T, Xd)
        Pd = L.softmax(Ld)
        f[f"dream{st}_conf"] = z(np.log(np.array([Pd[tg == u, u].mean() for u in range(NB)])))
        f[f"dream{st}_logit"] = z(np.array([Ld[tg == u, u].mean() for u in range(NB)]))
    return f


def pair_hit(score, vic):
    """score high = more likely victim; exact top-2 == victims."""
    return int(sorted(np.argsort(-np.asarray(score))[:2].tolist()) == sorted(vic))


def main(bank_dir):
    bank_dir = Path(bank_dir)
    bank = json.loads((bank_dir / "bank.json").read_text())
    insts = [bank["primary"]] + bank["fresh"] + [bank["wrong"]]
    rows = []
    for k, r in enumerate(insts):
        T = {kk: v for kk, v in np.load(bank_dir / r["files"]["source"]).items()}
        names = r["meta"]["names"]
        vic = r["meta"]["victims"]
        f = weight_features(T)
        f.update(function_features(T, names, 1000 + k))
        rows.append((r["id"], f, vic))
        print(r["id"], "done", flush=True)
    keys = sorted(rows[0][1])
    out = {"single_feature_hits": {}, "meta": {}}
    for key in keys:      # each statistic, both signs (optimistic: best sign per feature)
        hp = sum(pair_hit(f[key], v) for _, f, v in rows)
        hn = sum(pair_hit(-f[key], v) for _, f, v in rows)
        out["single_feature_hits"][key] = max(hp, hn)
    # privileged LOO logistic meta-predictor over the real bank nets
    X = np.stack([np.stack([f[k] for k in keys], 1) for _, f, _ in rows])        # [n_inst, 12, n_feat]
    Y = np.stack([np.isin(np.arange(NB), v).astype(float) for _, _, v in rows])
    for lam in (0.1, 1.0, 10.0):
        hits, aucs = 0, []
        for i in range(len(rows)):
            tr = [j for j in range(len(rows)) if j != i]
            Xt, Yt = X[tr].reshape(-1, X.shape[2]), Y[tr].reshape(-1)
            w = np.zeros(X.shape[2]); b = 0.0
            for _ in range(2000):
                p = 1 / (1 + np.exp(-(Xt @ w + b)))
                g = Xt.T @ (p - Yt) / len(Yt) + lam * w / len(Yt)
                w -= 0.5 * g; b -= 0.5 * float((p - Yt).mean())
            s = X[i] @ w + b
            hits += pair_hit(s, rows[i][2])
            pos, neg = s[Y[i] == 1], s[Y[i] == 0]
            aucs.append(float((pos[:, None] > neg[None, :]).mean()))
        out["meta"][f"lam{lam}"] = {"exact_pair_hits": hits, "n": len(rows), "mean_unit_auc": round(float(np.mean(aucs)), 3)}
    print(json.dumps(out, indent=1))
    (bank_dir / "qc_weightstat_meta.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
