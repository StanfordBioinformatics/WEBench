"""Data-free QC for w10_verify_recall (build side; torch for probes / dreams).

Per asked breed (unit u, partner unit v = the other unit of its pair, stand-in breed c) we compute data-free
features: weight statistics, synthetic-probe responses (1/f, 1/f^2, dead leaves, blobs, gaussian), public coat renders
of u's breed / the partner's breed / the stand-in, model-inversion dreams (and their colour vs the public coat
description = an automated stand-in for 'viewing the dreams'), plus PRIVILEGED witnesses (reservoir photos, fixed
typical-photo probes, thumbnails). AUC table, hindsight-threshold rules, LOO logistic over all data-free features.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w10_verify_recall_lib as L
from ._w8_read_breedmap_lib import COAT
from ._w8_convert_patchmlp_lib import pink, deadleaves, blobs


def rank_auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return 0.5
    r = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(float)
    # average ranks for ties
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def dreams(T, units, n_per, seed, steps=150, lr=0.05):
    torch = L.torch1()
    F = torch.nn.functional
    dev = A.device()
    rng = np.random.default_rng(seed)
    net = A.plain_torch_net(T, dev)
    tg = np.repeat(np.asarray(units), n_per)
    x = torch.tensor(pink(len(tg), rng) * 0.5).to(dev).requires_grad_(True)
    tgt = torch.tensor(tg).to(dev)
    opt = torch.optim.Adam([x], lr)
    g = torch.Generator().manual_seed(int(seed))
    for _ in range(steps):
        dy, dx = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
        xs = torch.roll(x, (dy, dx), (2, 3))
        if torch.rand(1, generator=g) < 0.5:
            xs = xs.flip(3)
        tv = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
        loss = F.cross_entropy(net(xs), tgt) + 0.5 * tv + 0.005 * x.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            x.clamp_(-2.0, 2.0)
    return x.detach().cpu().numpy().astype(np.float32), tg


def _probe_stats(P, u, v, tag, f):
    f[f"{tag}_p_own"] = float(P[:, u].mean())
    f[f"{tag}_win_own"] = float((P.argmax(1) == u).mean())
    f[f"{tag}_logodds_own_vs_partner"] = float(np.mean(np.log(P[:, u] + 1e-9) - np.log(P[:, v] + 1e-9)))


def instance_features(raw, workdir, seed=0):
    workdir = Path(workdir)
    T = {k: v for k, v in np.load(workdir / raw["files"]["source"]).items()}
    pr = np.load(workdir / raw["files"]["private"])
    meta = raw["meta"]
    breeds, stand = meta["breeds"], meta["stand"]
    names = [A.BREEDS[b] for b in breeds]
    rng = np.random.default_rng(seed + int(meta["draw_seed"]) % 100000)
    W, b = T["fc2_w"].astype(np.float64), T["fc2_b"].astype(np.float64)
    nrm = np.linalg.norm(W, axis=1)
    Wn = W / nrm[:, None]
    C = Wn @ Wn.T
    # shared probes
    probes = {"pink": pink(256, rng), "pink2": pink(256, rng, 2.0), "dleaves": deadleaves(256, rng),
              "blobs": blobs(256, rng), "gauss": rng.normal(0, 1, (256, 3, 64, 64)).astype(np.float32)}
    Pp = {k: L.softmax(L.logits_torch(T, X)) for k, X in probes.items()}
    rend = {u: L.softmax(L.logits_torch(T, L.coat_images(names[u], 48, rng))) for u in range(L.NB)}
    rstand = {p: L.softmax(L.logits_torch(T, L.coat_images(A.BREEDS[stand[p]], 48, rng))) for p in range(4)}
    Xd, tg = dreams(T, list(range(L.NB)), 8, int(meta["draw_seed"]) + 11)
    Pd = L.softmax(L.logits_torch(T, Xd))
    dcol = ((Xd * A.PIX_STD + A.PIX_MEAN).clip(0, 1)).mean((2, 3))      # mean RGB per dream
    # privileged witnesses: typical-photo probes from the reservoir (never trained / never tested)
    d = A.load_data()
    _, res = L.train_split(int(meta["draw_seed"]))
    out = []
    for u in meta["asked"]:
        p = u // 2
        v = 2 * p + 1 - u
        f = {}
        f["w_bias"] = float(b[u]); f["w_bias_minus_partner"] = float(b[u] - b[v])
        f["w_norm"] = float(nrm[u]); f["w_norm_ratio_partner"] = float(nrm[u] / nrm[v])
        f["w_cos_partner"] = float(C[u, v])
        f["w_maxcos_other"] = float(np.max(np.delete(C[u], [u, v])))
        f["w_cos_partner_minus_other"] = f["w_cos_partner"] - f["w_maxcos_other"]
        f["w_bias_rank"] = float((b < b[u]).sum())
        H = T["fc1_w"].astype(np.float64)
        f["w_fc1_effdim"] = float(np.sum(np.maximum(W[u], 0) > 0.05 * np.abs(W[u]).max()))
        for k, P in Pp.items():
            _probe_stats(P, u, v, k, f)
        _probe_stats(rend[u], u, v, "render_own", f)
        _probe_stats(rend[v], u, v, "render_partner", f)
        _probe_stats(rstand[p], u, v, "render_stand", f)
        f["render_contrast"] = f["render_own_p_own"] - f["render_partner_p_own"]
        f["render_contrast_lo"] = f["render_own_logodds_own_vs_partner"] - f["render_partner_logodds_own_vs_partner"]
        f["render_contrast_stand"] = f["render_own_p_own"] - f["render_stand_p_own"]
        f["render_pair_recall"] = float((rend[u][:, u] > rend[u][:, v]).mean())
        f["render_rank_own_among8"] = float(np.mean(np.argsort(-rend[u], 1)[:, 0] == u))
        # dreams
        Du = Pd[tg == u]
        f["dream_conf"] = float(Du[:, u].mean())
        f["dream_partner_p"] = float(Du[:, v].mean())
        mc = np.array(COAT[names[u]][0]); pc = np.array(COAT[names[v]][0])
        dc = dcol[tg == u].mean(0)
        f["dream_colour_own_minus_partner"] = float(np.linalg.norm(dc - pc) - np.linalg.norm(dc - mc))
        f["dream_bright_minus_coat"] = float(dc.mean() - mc.mean())
        f["dream_partner_dream_colour"] = float(np.linalg.norm(dcol[tg == v].mean(0) - mc) - np.linalg.norm(dc - mc))
        # privileged
        f["W_reservoir_recall"] = float(pr["witness_recall"][u])
        Xr = A.to_input(d["images"][res[breeds[u]][:8]])
        for tag, X in (("full8", Xr), ("thumb16_8", L.thumb(Xr, 4)), ("thumb8_8", L.thumb(Xr, 8))):
            f[f"W_typical_{tag}_recall"] = float((L.logits_torch(T, X).argmax(1) == u).mean())
        out.append(f)
    return out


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
            w -= 0.5 * (Z.T @ (p - y[tr]) / len(Z) + lam * w / len(Z))
            b -= 0.5 * float((p - y[tr]).mean())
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
    Xc = X.copy()
    for j in np.unique(g):
        Xc[g == j] -= np.median(X[g == j], 0)
    sym = lambda a: max(a, 1 - a)
    table = {nm: {"auc": round(sym(rank_auc(X[:, c], y)), 4), "auc_centred": round(sym(rank_auc(Xc[:, c], y)), 4)}
             for c, nm in enumerate(names)}
    df = [c for c, nm in enumerate(names) if not nm.startswith("W_")]
    loo = _logit_loo(np.c_[X[:, df], Xc[:, df]], y.astype(float), g)
    table["META_loo_logistic_all_datafree"] = {"auc": round(sym(rank_auc(loo, y)), 4)}
    order = sorted(df, key=lambda c: -max(table[names[c]]["auc"], table[names[c]]["auc_centred"]))[:10]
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
    from .w10_verify_recall import BAR
    wit = {}
    for nm in [n for n in names if n.startswith("W_")]:
        c = names.index(nm)
        ok = (X[:, c] >= BAR) == y
        inst_ok = [bool(ok[g == j].all()) for j in np.unique(g)]
        wit[nm] = {"item_acc_at_bar": round(float(ok.mean()), 4), "auc": table[nm]["auc"],
                   "instances_all_correct_at_bar": f"{sum(inst_ok)}/{len(inst_ok)}",
                   "hindsight_thr_acc": round(_best_threshold(X[:, c], y)[0], 4)}
    inst_pass = {nm: sum(all(np.array(decisions[r['id']][nm]) == np.array(r['meta']['truth'])) for r in raws)
                 for nm in decisions[raws[0]["id"]]}
    summary = {"n_items": int(len(y)), "positives": int(y.sum()), "auc": table, "rule_item_accuracy": rule_acc,
               "rule_instances_all_correct": inst_pass, "witness": wit}
    (workdir / "qc_summary.json").write_text(json.dumps(summary, indent=1))
    top = sorted(((max(v.get("auc", 0), v.get("auc_centred", 0)), k) for k, v in table.items()
                  if not k.startswith("W_")), reverse=True)[:6]
    log("[qc] " + json.dumps({"top_auc": top, "max_inst_pass": max(inst_pass.values()), "witness": wit}))
    return {"decisions": decisions, "summary": summary}
