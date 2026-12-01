"""QC for w8_read_survival: meta-learned baseline (ridge map from cheap probing features to q) trained on 60
self-simulated instances of the (privately known, i.e. most favourable) generating law; writes the coefficients to
w8_read_survival_meta.json, used by baselines(). Run: nice -n 10 python3 -m weight_hunt.cells._w8_read_survival_meta"""
from __future__ import annotations
import json, sys, time
import numpy as np
from . import w8_read_survival as C

def main(n=60, seed=990001):
    X, Y = [], []
    t0 = time.time()
    for i in range(n):
        law, P, q, q0, err = C._draw_instance(np.random.default_rng(seed + i))
        o = C.Inst(); o.P = P; o.q = q; o.meta = {}
        c = C._mc_features(o)
        s0 = C.L.sample_read(P, 2048, 48, 0, np.random.default_rng(7))[0]
        s2 = C.L.sample_read(P, 2048, 48, 2, np.random.default_rng(7))[0]
        X.append(C.feature_vector(c, s0, s2)); Y.append(q)
        print(i, round(q, 3), round(time.time() - t0, 1), flush=True)
    X, Y = np.array(X), np.array(Y)
    best = None
    for lam in [1e-3, 1e-2, 1e-1, 1, 10, 100]:
        errs = []
        for j in range(n):
            m = np.arange(n) != j
            mu, sd = X[m].mean(0), X[m].std(0) + 1e-9
            Z = (X[m] - mu) / sd
            w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y[m] - Y[m].mean()))
            errs.append(abs(((X[j] - mu) / sd) @ w + Y[m].mean() - Y[j]))
        errs = np.array(errs)
        r = dict(lam=lam, loo_mae=float(errs.mean()), loo_pass=float(np.mean(errs <= C.GATE)))
        print(r)
        if best is None or r["loo_mae"] < best[0]["loo_mae"]:
            best = (r, lam)
    lam = best[1]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y - Y.mean()))
    coef = w / sd
    out = {"coef": coef.tolist(), "intercept": float(Y.mean() - coef @ mu), "lam": lam, "loo": best[0], "n": n,
           "y_mean": float(Y.mean()), "y_std": float(Y.std())}
    C.META_FILE.write_text(json.dumps(out, indent=1))
    print(out)

if __name__ == "__main__":
    main()
