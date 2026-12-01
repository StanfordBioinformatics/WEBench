"""Data-free features of (teacher, student) pairs for w8_verify_distil QC (build side; torch for dreams / attacks).

Every feature uses only the given weights and self-made inputs (no photos). Larger = 'more likely meets' is NOT
assumed; AUC is reported as max(AUC, 1-AUC) in the QC.
"""
from __future__ import annotations

import numpy as np

from . import _w8_convert_patchmlp_lib as P

FAMILIES = ("gauss", "uniform", "pink", "deadleaves", "blobs")


def probe_sets(T, seed, n=256):
    """Instance-level probe sets (shared by all students of the teacher; independent of the training draws)."""
    rng = np.random.default_rng(seed)
    S = {k: P.synthetic(k, n, rng) for k in FAMILIES}
    S["pink_a2"] = P.pink(n, rng, alpha=2.0)
    S["dreams"] = P.dreams(T, n, int(seed) + 3, steps=200)
    S["dreams_strong"] = P.dreams(T, n, int(seed) + 5, steps=400, lr=0.08)
    # mixtures of two dreams / dream + dead leaves (interpolation probes)
    k = rng.integers(0, n, (n, 2))
    lam = rng.uniform(0.3, 0.7, (n, 1, 1, 1)).astype(np.float32)
    S["dream_mix"] = lam * S["dreams"][k[:, 0]] + (1 - lam) * S["deadleaves"][k[:, 1]]
    S["adv_pink"] = adversarial(T, S["pink"], int(seed) + 9)
    return S


def adversarial(T, X, seed, eps=0.15, steps=10):
    """PGD (L_inf eps in standardised units) away from the teacher's own prediction."""
    import torch
    torch.set_num_threads(1)
    F = torch.nn.functional
    d = P.dev()
    net = P.A.plain_torch_net(T, d)
    x0 = torch.tensor(X).to(d)
    with torch.no_grad():
        y = net(x0).argmax(1)
    x = x0.clone().requires_grad_(True)
    for _ in range(steps):
        loss = F.cross_entropy(net(x), y)
        g, = torch.autograd.grad(loss, x)
        with torch.no_grad():
            x += eps / 4 * g.sign()
            x.copy_(torch.max(torch.min(x, x0 + eps), x0 - eps))
    return x.detach().cpu().numpy().astype(np.float32)


def _softmax(L):
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


def _cka(A_, B_):
    A_ = A_ - A_.mean(0)
    B_ = B_ - B_.mean(0)
    num = np.linalg.norm(A_.T @ B_) ** 2
    return float(num / (np.linalg.norm(A_.T @ A_) * np.linalg.norm(B_.T @ B_) + 1e-12))


def student_pooled(Q, X):
    V = P.patches_np(X)
    t = np.maximum(V @ Q["E"].T.astype(np.float32) + Q["P"].astype(np.float32), 0)
    u = np.maximum(t @ Q["M"].T.astype(np.float32) + Q["m"].astype(np.float32), 0)
    return u.mean(1)


def features(T, Q, S, TL):
    """TL: dict family -> teacher logits on S[family]."""
    f = {}
    for k, X in S.items():
        L = P.tgt_logits_np(Q, X)
        f[f"agree_{k}"] = float((L.argmax(1) == TL[k].argmax(1)).mean())
        pt, ps = _softmax(TL[k]), _softmax(L)
        f[f"kl_{k}"] = float((pt * (np.log(pt + 1e-9) - np.log(ps + 1e-9))).sum(1).mean())
        f[f"conf_{k}"] = float(ps.max(1).mean())
        f[f"ent_{k}"] = float(-(ps * np.log(ps + 1e-9)).sum(1).mean())
    Xc = np.concatenate([S["pink"][:128], S["deadleaves"][:128], S["dreams"][:128]])
    gs = student_pooled(Q, Xc)
    gt = P.A.features_np(T, Xc)
    f["cka_pooled"] = _cka(gs, gt)
    f["cka_logits"] = _cka(P.tgt_logits_np(Q, Xc), P.A.logits_np(T, Xc))
    for k in ("E", "P", "M", "G", "O"):
        f[f"norm_{k}"] = float(np.linalg.norm(Q[k]))
    f["norm_ob"] = float(np.linalg.norm(Q["ob"]))
    E = Q["E"].reshape(-1, 3, 8, 8)
    f["E_smooth"] = float((np.abs(np.diff(E, axis=2)).mean() + np.abs(np.diff(E, axis=3)).mean()) / (np.abs(E).mean() + 1e-12))
    f["E_colour_corr"] = float(np.mean([np.corrcoef(E[:, a].reshape(len(E), -1).ravel(), E[:, b].reshape(len(E), -1).ravel())[0, 1]
                                        for a, b in ((0, 1), (0, 2), (1, 2))]))
    sv = np.linalg.svd(Q["E"], compute_uv=False)
    f["E_effrank"] = float(sv.sum() ** 2 / (sv ** 2).sum())
    f["P_var"] = float(Q["P"].var(0).mean())
    # alignment of the student head classes with the teacher head: correlation of class-mean logits on dreams
    Ld = P.tgt_logits_np(Q, S["dreams"])
    f["dream_class_diag"] = float(np.mean([Ld[TL["dreams"].argmax(1) == c, c].mean() - Ld[TL["dreams"].argmax(1) == c].mean()
                                           for c in range(Ld.shape[1]) if (TL["dreams"].argmax(1) == c).any()]))
    # temperature-free relative confidence features (differences of mean max-softmax / entropy between families)
    for k in ("blobs", "pink_a2", "dream_mix", "dreams", "deadleaves"):
        f[f"rconf_{k}_vs_pink"] = f[f"conf_{k}"] - f["conf_pink"]
        f[f"rent_{k}_vs_pink"] = f[f"ent_{k}"] - f["ent_pink"]
    Lb, Lp = P.tgt_logits_np(Q, S["blobs"]), P.tgt_logits_np(Q, S["pink"])
    mg = lambda L: float(np.mean(np.sort(L, 1)[:, -1] - np.sort(L, 1)[:, -2]))
    f["margin_ratio_blobs_pink"] = mg(Lb) / (mg(Lp) + 1e-9)
    # decoy-aware residual disagreement: estimate the synthetic decoy class set from the training-like families, then
    # measure disagreement on every family restricted to teacher classes outside that set
    tl = np.concatenate([TL[k].argmax(1) for k in ("pink", "deadleaves", "dreams")])
    sl = np.concatenate([P.tgt_logits_np(Q, S[k]).argmax(1) for k in ("pink", "deadleaves", "dreams")])
    dec = [c for c in range(TL["pink"].shape[1]) if (tl == c).sum() >= 3 and (sl[tl == c] == c).mean() < 0.5]
    f["decoy_size_est"] = float(len(dec))
    for k in ("blobs", "pink_a2", "dream_mix", "adv_pink", "dreams_strong", "deadleaves"):
        t_, s_ = TL[k].argmax(1), P.tgt_logits_np(Q, S[k]).argmax(1)
        m = ~np.isin(t_, dec)
        f[f"resid_dis_{k}"] = float((t_[m] != s_[m]).mean()) if m.any() else 0.0
    return f


def rank_auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(x)) + 1.0
    # average ties
    from collections import defaultdict
    g = defaultdict(list)
    for i, v in enumerate(x):
        g[v].append(i)
    for idx in g.values():
        if len(idx) > 1:
            r[idx] = r[idx].mean()
    n1, n0 = y.sum(), (~y).sum()
    auc = (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(max(auc, 1 - auc))
