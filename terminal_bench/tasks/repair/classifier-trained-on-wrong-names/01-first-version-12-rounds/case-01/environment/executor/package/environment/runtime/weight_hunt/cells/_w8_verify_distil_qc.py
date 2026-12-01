"""QC for w8_verify_distil (build side): data-free features of every bank student, AUC per rule, hindsight threshold
rules, leave-one-instance-out logistic predictor (upper bound of a meta-learned predictor), and the privileged
'natural photo' witnesses (reservoir photos of the teacher's breeds; photos of OTHER breeds)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_convert_patchmlp_lib as P
from . import _w8_verify_distil_feats as FE


def student_dreams(Q, n, seed, steps=150, lr=0.05):
    """Model inversion of a STUDENT (classes in rotation, TV/L2 priors, jitter/flip)."""
    import torch
    torch.set_num_threads(1)
    F = torch.nn.functional
    d = P.dev()
    st = P.Student(0, d)
    st.load(Q)
    for p in st.p.values():
        p.requires_grad_(False)
    rng = np.random.default_rng(seed)
    x = torch.tensor(P.pink(n, rng) * 0.5).to(d).requires_grad_(True)
    tgt = torch.tensor(np.arange(n) % P.NC).to(d)
    opt = torch.optim.Adam([x], lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        dy, dx = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
        xs = torch.roll(x, (dy, dx), (2, 3))
        tv = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
        loss = F.cross_entropy(st(xs), tgt) + 0.5 * tv + 0.005 * x.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            x.clamp_(-2.0, 2.0)
    return x.detach().cpu().numpy().astype(np.float32)


def instance_features(raw, workdir):
    from .w8_verify_distil import load_instance, K
    inst = load_instance(raw, workdir)
    T = inst.T
    seed = int(raw["meta"]["seed"]) % (1 << 30)
    S = FE.probe_sets(T, seed + 17, n=192)
    TL = {k: P.src_logits_torch(T, X) for k, X in S.items()}
    rows = []
    for i in range(K):
        f = FE.features(T, inst.S[i], S, TL)
        Xd = student_dreams(inst.S[i], 96, seed + 31 + i)
        f["sdream_teacher_agree"] = float((P.src_logits_torch(T, Xd).argmax(1) == np.arange(96) % P.NC).mean())
        rows.append(f)
    # teacher-level data-free features (shared by the six students of an instance)
    pt = np.exp(TL["pink"] - TL["pink"].max(1, keepdims=True)); pt /= pt.sum(1, keepdims=True)
    tf = {"T_conf_pink": float(pt.max(1).mean()), "T_norm_fc2": float(np.linalg.norm(T["fc2_w"])),
          "T_nclass_pink": float(len(np.unique(TL["pink"].argmax(1)))),
          "T_conf_dreams": float(np.exp(TL["dreams"].max(1) - np.log(np.exp(TL["dreams"]).sum(1))).mean())}
    for i in range(K):
        rows[i].update(tf)
    # privileged witnesses (natural photos; NOT data-free)
    d = A.load_data()
    br = np.asarray(raw["meta"]["breeds"])
    oth = np.where(~np.isin(d["breed"], br) & (d["split"] == 1))[0]
    oth = np.random.default_rng(seed).choice(oth, 400, replace=False)
    Xo = A.to_input(d["images"][oth])
    to = A.logits_np(T, Xo).argmax(1)
    for i in range(K):
        rows[i]["W_otherbreeds_agree"] = float((P.tgt_logits_np(inst.S[i], Xo).argmax(1) == to).mean())
        ra = raw["meta"]["students"][i].get("reservoir_agree")
        rows[i]["W_reservoir_agree"] = float(ra) if ra is not None else float("nan")
    return rows


def _best_threshold(x, y):
    xs = np.unique(x)
    cands = np.r_[xs[0] - 1, (xs[1:] + xs[:-1]) / 2, xs[-1] + 1]
    best = (-1, 0, 1)
    for t in cands:
        for sgn in (1, -1):
            acc = float(((sgn * (x - t) > 0) == y).mean())
            if acc > best[0]:
                best = (acc, float(t), sgn)
    return best


def _logit_loo(Xf, y, groups, lam=1.0):
    pred = np.zeros(len(y))
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-9
        Z, Zt = (Xf[tr] - mu) / sd, (Xf[te] - mu) / sd
        w, b = np.zeros(Z.shape[1]), 0.0
        for _ in range(500):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            gw = Z.T @ (p - y[tr]) / len(Z) + lam * w / len(Z)
            gb = float((p - y[tr]).mean())
            w -= 0.5 * gw
            b -= 0.5 * gb
        pred[te] = Zt @ w + b
    return pred


def datafree_qc(raws, workdir, log=print):
    workdir = Path(workdir)
    cache = workdir / "qc_features.json"
    feats = json.loads(cache.read_text()) if cache.exists() else {}
    for r in raws:
        if r["id"] not in feats:
            feats[r["id"]] = instance_features(r, workdir)
            cache.write_text(json.dumps(feats))
            log(f"[qc] features {r['id']}")
    names = sorted(feats[raws[0]["id"]][0])
    X, y, g = [], [], []
    for j, r in enumerate(raws):
        for i, f in enumerate(feats[r["id"]]):
            X.append([f[k] for k in names])
            y.append(bool(r["meta"]["truth"][i]))
            g.append(j)
    X, y, g = np.array(X, float), np.array(y, bool), np.array(g)
    # within-instance centred versions (remove teacher-level variation)
    Xc = X.copy()
    for j in np.unique(g):
        Xc[g == j] -= np.median(X[g == j], 0)
    table = {}
    for c, nm in enumerate(names):
        table[nm] = {"auc": round(FE.rank_auc(X[:, c], y), 4), "auc_centred": round(FE.rank_auc(Xc[:, c], y), 4)}
    df = [c for c, nm in enumerate(names) if not nm.startswith("W_")]
    loo = _logit_loo(np.c_[X[:, df], Xc[:, df]], y.astype(float), g)
    table["META_loo_logistic_all_datafree"] = {"auc": round(FE.rank_auc(loo, y), 4)}
    # hindsight threshold rules: the 8 data-free rules with the highest AUC (raw or centred) + the LOO predictor
    order = sorted(df, key=lambda c: -max(table[names[c]]["auc"], table[names[c]]["auc_centred"]))[:8]
    decisions = {r["id"]: {} for r in raws}
    rule_acc = {}
    for c in order:
        for tag, M in (("raw", X), ("centred", Xc)):
            acc, t, sgn = _best_threshold(M[:, c], y)
            nm = f"rule_{tag}|{names[c]}"
            rule_acc[nm] = round(acc, 4)
            for j, r in enumerate(raws):
                decisions[r["id"]][nm] = [bool(v) for v in (sgn * (M[g == j, c] - t) > 0)]
    acc, t, sgn = _best_threshold(loo, y)
    rule_acc["rule|META_loo_logistic"] = round(acc, 4)
    for j, r in enumerate(raws):
        decisions[r["id"]]["rule|META_loo_logistic"] = [bool(v) for v in (sgn * (loo[g == j] - t) > 0)]
    # privileged witnesses
    from .w8_verify_distil import BAR
    wit = {}
    for nm in ("W_reservoir_agree", "W_otherbreeds_agree"):
        c = names.index(nm)
        if not np.all(np.isfinite(X[:, c])):
            continue
        wit[nm + ">=BAR"] = round(float(((X[:, c] >= BAR) == y).mean()), 4)
        wit[nm + "|hindsight_thr"] = round(_best_threshold(X[:, c], y)[0], 4)
        inst_ok = [bool((((X[g == j, c] >= BAR) == y[g == j])).all()) for j in np.unique(g)]
        wit[nm + ">=BAR|instances_all_correct"] = f"{sum(inst_ok)}/{len(inst_ok)}"
    inst_pass = {nm: f"{sum(all(np.array(decisions[r['id']][nm]) == np.array(r['meta']['truth'])) for r in raws)}/{len(raws)}"
                 for nm in decisions[raws[0]["id"]]}
    summary = {"n_students": int(len(y)), "positives": int(y.sum()), "auc": table, "rule_student_accuracy": rule_acc,
               "rule_instances_all_correct": inst_pass, "witness": wit}
    (workdir / "qc_summary.json").write_text(json.dumps(summary, indent=1))
    log("[qc] " + json.dumps({"max_auc": max((max(v.get("auc", 0), v.get("auc_centred", 0)), k) for k, v in table.items()
                                             if not k.startswith("W_")), "witness": wit}))
    return {"decisions": decisions, "summary": summary}
