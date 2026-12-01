"""Red team for w8_diagnose_normstats: meta-learned localisation (lead update 10:30).

(a) SELF-SIMULATED meta-model (what a no-data agent can do): >= 50 networks of the public architecture/procedure
    trained on synthetic raw profiles (class-structured low-rank + diagonal Gaussian in the standardised space, with
    (mean, sd) pairs resampled from the given instance's own pairs), the stated fault + both admission rules applied,
    per-feature data-free descriptors -> logistic regression (corrupted or not); applied to every bank instance:
    top-6 mask, repair = the meta-model's best derangement guess (learned ridge map descriptors -> healthy pair).
(b) PRIVILEGED meta-model (upper bound, uses REAL-data instances no agent can build): same descriptors, trained on
    real-data instances with their true masks, leave-one-instance-out.
Usage: python3 -m weight_hunt.cells._w8_diagnose_normstats_redteam <bank_dir> <calib_dir> <out.json>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from . import w8_diagnose_normstats as M


def descriptors(src, seed=0):
    m, s = src["mean"], src["sd"]
    ls = np.log(s)
    W = src["W1"]
    cn = np.linalg.norm(W, axis=0)
    pm, pls = M._knn_pred(src)
    rm, rls = M._ridge_pred(src)
    Y = np.stack([m, ls], 1)
    Yc = Y - np.median(Y, 0)
    maha = np.einsum("ij,jk,ik->i", Yc, np.linalg.inv(np.cov(Y.T) + 1e-9 * np.eye(2)), Yc)
    Z = M._dreams(src, n=120, steps=80, seed=seed)
    a1 = Z @ W.T + src["b1"]
    sens = (np.abs(W) * (a1 > 0).mean(0)[:, None]).sum(0)
    rng = np.random.default_rng(seed)
    Xs = m + s * rng.standard_normal((256, M.D_IN))
    L0 = M._logits(src, Xs)
    p0 = L0.argmax(1)
    flip = np.zeros(M.D_IN)
    for f in range(M.D_IN):
        X2 = Xs.copy()
        X2[:, f] = m[f] + 3 * s[f]
        flip[f] = (M._logits(src, X2).argmax(1) != p0).mean()
    rk = lambda v: np.argsort(np.argsort(v)) / (len(v) - 1)
    F = np.stack([rk(cn), rk(sens), rk(flip), rk(maha), rk(m), rk(ls), np.abs(m - pm) / np.exp(pls),
                  np.abs(ls - pls), np.abs(m - rm) / max(np.std(m - rm), 1e-9), np.abs(ls - rls),
                  rk(np.abs(Z.mean(0))), rk(Z.std(0)), (W > 0).mean(0), rk(np.abs(W).max(0))], 1)
    return F


def _logreg(F, y, lam=1e-2, it=400):
    mu, sd = F.mean(0), F.std(0) + 1e-9
    X = np.hstack([(F - mu) / sd, np.ones((len(F), 1))])
    w = np.zeros(X.shape[1])
    for _ in range(it):  # Newton
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + lam * w
        H = (X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return lambda G: np.hstack([(G - mu) / sd, np.ones((len(G), 1))]) @ w


def simulate(src_pairs, seed, log=print):
    """One self-simulated instance: synthetic raw profiles + public training procedure + stated fault/admission."""
    rng = np.random.default_rng(seed)
    D, n_per = M.D_IN, 14
    pi = rng.permutation(len(src_pairs[0]))
    hm0, hs0 = src_pairs[0][pi], src_pairs[1][pi]
    r = 12
    A = rng.standard_normal((D, r)) * rng.uniform(0.3, 1.0)
    cls = rng.standard_normal((M.NC, D)) * 0.6 + (rng.standard_normal((M.NC, r)) @ A.T) * 0.3
    y = np.repeat(np.arange(M.NC), n_per)
    Zt = cls[y] + rng.standard_normal((len(y), r)) @ A.T * 0.6 + rng.standard_normal((len(y), D)) * 0.7
    Xtr = hm0 + hs0 * (Zt - Zt.mean(0)) / Zt.std(0)
    hm, hs = Xtr.mean(0), Xtr.std(0)
    P = M._train(np.clip((Xtr - hm) / hs, -M.CLIP, M.CLIP), y, int(seed % (2**31)))
    H = dict(P, mean=hm, sd=hs)
    a_tr = M._acc(H, Xtr, y)
    for _ in range(3000):
        c = np.sort(rng.choice(D, M.K, replace=False))
        while True:
            p = rng.permutation(M.K)
            if not np.any(p == np.arange(M.K)):
                break
        gm, gs = hm.copy(), hs.copy()
        gm[c], gs[c] = hm[c[p]], hs[c[p]]
        if not np.all((np.abs(gm[c] - hm[c]) / hs[c] >= M.MIN_DEV_MEAN) |
                      (np.abs(np.log(gs[c] / hs[c])) >= math.log(M.MIN_DEV_SDRATIO))):
            continue
        C = dict(P, mean=gm, sd=gs)
        if 100 * (a_tr - M._acc(C, Xtr, y)) >= M.MIN_DROP_PP:
            mask = np.zeros(D, bool)
            mask[c] = True
            return C, mask, (hm, hs)
    return None


def load_insts(d):
    d = Path(d)
    out = []
    if (d / "bank.json").exists():
        b = json.loads((d / "bank.json").read_text())
        raws = [b["primary"]] + b["fresh"] + [b["wrong"]]
    else:
        cal = json.loads((d / "calibration.json").read_text())
        raws = [{"id": f"calib{r['seed']}", "files": {k: f"calib{r['seed']}_{k}.npz" for k in ("data", "source", "private")},
                 "meta": r["meta"]} for r in cal["rows"]]
    for raw in raws:
        out.append((raw["id"], M.Inst(raw, d)))
    return out


def main(bank_dir, calib_dir, out_path, n_sim=60):
    bank = load_insts(bank_dir)
    calib = load_insts(calib_dir)
    res = {"self_simulated": {}, "privileged_loo": {}}
    # (a) self-simulated meta-model: simulated instances use the primary's own given pairs (any instance works)
    src0 = bank[0][1].src
    Fs, ys, Ts, Ms = [], [], [], []
    for t in range(n_sim):
        sim = simulate((src0["mean"], src0["sd"]), 9000 + t)
        if sim is None:
            continue
        C, mask, (hm, hs) = sim
        Fs.append(descriptors(C, t))
        ys.append(mask.astype(float))
        Ts.append(np.stack([hm, np.log(hs)], 1))
    F, y = np.vstack(Fs), np.concatenate(ys)
    clf = _logreg(F, y)
    res["self_simulated"]["n_sim_instances"] = len(Fs)
    sc_in = clf(F)
    res["self_simulated"]["in_sample_mean_hits"] = float(np.mean([np.sum(mm[np.argsort(-sc_in[i * M.D_IN:(i + 1) * M.D_IN])[:M.K]] > 0)
                                                                  for i, mm in enumerate(ys)]))
    rows = {}
    for iid, inst in bank:
        sc = clf(descriptors(inst.src, 0))
        idx = np.argsort(-sc)[:M.K]
        hits = int(inst.true_mask[idx].sum())
        # repair: try every derangement of the given pairs among the flagged set, pick the one whose pairs are
        # closest to the kNN prediction (the best data-free repair signal); grade it
        pm, pls = M._knn_pred(inst.src)
        best, bestv = None, np.inf
        import itertools
        for p in itertools.permutations(range(M.K)):
            if any(p[i] == i for i in range(M.K)):
                continue
            pp = idx[list(p)]
            v = np.sum((inst.src["mean"][pp] - pm[idx]) ** 2 / np.exp(2 * pls[idx]) + (np.log(inst.src["sd"][pp]) - pls[idx]) ** 2)
            if v < bestv:
                best, bestv = pp, v
        prm = M._flag(inst.src, idx)
        prm["mean"][idx] = inst.src["mean"][best]
        prm["sd"][idx] = inst.src["sd"][best]
        e = M.evaluate(inst, prm)
        rows[iid] = {"hits": hits, "success": e["success"], "stats_ok": e["stats_ok"], "acc_diff_pp": e["acc_diff_pp"],
                     "score": e["score"]}
    res["self_simulated"]["bank"] = rows
    # (b) privileged LOO on real-data instances (bank + calibration)
    allI = bank + calib
    FF = [descriptors(inst.src, 0) for _, inst in allI]
    YY = [inst.true_mask.astype(float) for _, inst in allI]
    loo = {}
    for i, (iid, inst) in enumerate(allI):
        tr = [j for j in range(len(allI)) if j != i]
        c2 = _logreg(np.vstack([FF[j] for j in tr]), np.concatenate([YY[j] for j in tr]))
        idx = np.argsort(-c2(FF[i]))[:M.K]
        loo[iid] = int(inst.true_mask[idx].sum())
    res["privileged_loo"] = {"hits": loo, "exact": sum(v == M.K for v in loo.values()),
                             "mean_hits": float(np.mean(list(loo.values()))), "n": len(loo),
                             "chance_mean_hits": M.K * M.K / M.D_IN}
    Path(out_path).write_text(json.dumps(M.cm.plain(res), indent=1))
    print(json.dumps({"self_sim_n": len(Fs), "self_sim_in_sample_hits": res["self_simulated"]["in_sample_mean_hits"],
                      "self_sim_bank_hits": [v["hits"] for v in rows.values()],
                      "self_sim_bank_pass": sum(v["success"] for v in rows.values()),
                      "priv_loo": res["privileged_loo"]["mean_hits"], "priv_exact": res["privileged_loo"]["exact"]}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
