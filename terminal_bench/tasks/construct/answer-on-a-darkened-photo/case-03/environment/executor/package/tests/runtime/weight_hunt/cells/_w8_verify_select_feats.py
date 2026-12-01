"""Data-free features of a set of candidate CNNs for w8_verify_select QC (calibration + baselines).

Families: weight statistics (||W|| per layer, head geometry, first-layer colour/shape statistics), synthetic probes
(Gaussian, uniform pixels, smooth / 1-over-f noise, colour blobs, gratings, mixtures), cross-candidate consensus /
KL-to-ensemble on generated inputs, input-gradient norms, class dreams (own margin reached, transfer of own dreams to
the other candidates, agreement on the other candidates' dreams). Every feature also has a within-instance relative
version (value minus instance median). Probe seeds are fixed and independent of the construction.
"""
from __future__ import annotations

import numpy as np

from . import _w8_verify_select_lib as L

_P = {}


def _probes():
    if _P:
        return _P
    torch = L._torch()
    g = np.random.default_rng(424242)
    n = 96
    mean, std = L.MEAN[None, :, None, None], L.STD[None, :, None, None]
    to_std = lambda u: ((u - mean) / std).astype(np.float32)
    P = {}
    P["gauss1"] = g.normal(0, 1, (n, 3, 64, 64)).astype(np.float32)
    P["gauss05"] = g.normal(0, 0.5, (n, 3, 64, 64)).astype(np.float32)
    P["uniform"] = to_std(g.random((n, 3, 64, 64)))
    sm = torch.nn.functional.avg_pool2d(torch.as_tensor(g.normal(0, 1, (n, 3, 64, 64)).astype(np.float32)), 9, 1, 4).numpy()
    P["smooth"] = (sm / sm.std()).astype(np.float32)
    # 1/f ("pink") noise with correlated channels: natural-image-like power spectrum
    fy, fx = np.meshgrid(np.fft.fftfreq(64), np.fft.fftfreq(64), indexing="ij")
    amp = 1.0 / np.maximum(np.sqrt(fx ** 2 + fy ** 2), 1.0 / 64)
    pk = []
    for _ in range(n):
        base = np.real(np.fft.ifft2(np.fft.fft2(g.normal(0, 1, (64, 64))) * amp))
        cols = [base * (0.7 + 0.3 * g.random()) + 0.3 * np.real(np.fft.ifft2(np.fft.fft2(g.normal(0, 1, (64, 64))) * amp)) for _ in range(3)]
        im = np.stack(cols)
        im = (im - im.mean()) / (im.std() + 1e-8) * 0.22 + g.uniform(0.3, 0.6)
        pk.append(np.clip(im, 0, 1))
    P["pink"] = to_std(np.array(pk))
    yy, xx = np.mgrid[0:64, 0:64]
    bl = []
    for _ in range(n):
        im = np.ones((3, 64, 64)) * g.random((3, 1, 1))
        for _ in range(g.integers(2, 6)):
            cy, cx, ry, rx = g.uniform(0, 64), g.uniform(0, 64), g.uniform(4, 24), g.uniform(4, 24)
            m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
            im[:, m] = g.random((3, 1))
        bl.append(im)
    P["blobs"] = to_std(np.array(bl))
    gr = []
    for _ in range(n):
        th, fr, ph = g.uniform(0, np.pi), g.uniform(0.05, 0.4), g.uniform(0, 6.3)
        s = 0.5 + 0.4 * np.sin(fr * (np.cos(th) * xx + np.sin(th) * yy) + ph)
        gr.append(np.stack([s * g.uniform(0.5, 1) for _ in range(3)]))
    P["gratings"] = to_std(np.array(gr))
    P["mix"] = (0.5 * P["pink"] + 0.5 * P["blobs"][g.permutation(n)]).astype(np.float32)
    _P.update(P)
    return _P


def _logits(net, X):
    torch = L._torch()
    with torch.no_grad():
        return net(torch.as_tensor(X).to(L.dev())).cpu().numpy().astype(np.float64)


def _lsm(l):
    l = l - l.max(1, keepdims=True)
    return l - np.log(np.exp(l).sum(1, keepdims=True))


def _dreams(net, seed, n=12, steps=40, lr=0.05, l2=0.02):
    """Class dreams from pink-noise starts with a TV prior (Adam on the input)."""
    torch = L._torch()
    P = _probes()
    out = {}
    for c in (0, 1):
        g = np.random.default_rng([seed, c])
        x = torch.as_tensor(P["pink"][g.choice(len(P["pink"]), n, replace=False)].copy()).to(L.dev()).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=lr)
        for _ in range(steps):
            l = net(x)
            tv = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
            loss = -(l[:, c] - l[:, 1 - c]).mean() + l2 * (x ** 2).mean() + 0.3 * tv
            opt.zero_grad()
            loss.backward()
            opt.step()
        out[c] = x.detach().cpu().numpy().astype(np.float32)
    return out


def _gradnorm(net, X):
    torch = L._torch()
    x = torch.as_tensor(X).to(L.dev()).requires_grad_(True)
    l = net(x)
    (l[:, 1] - l[:, 0]).sum().backward()
    return float(x.grad.flatten(1).norm(dim=1).mean().cpu())


def instance_features(cands):
    """Per-candidate data-free features (list of dicts, one per candidate) incl. within-instance relative values."""
    torch = L._torch()
    P = _probes()
    nets = [L.params_to_net(c) for c in cands]
    N = len(cands)
    F = [dict() for _ in range(N)]
    for i, c in enumerate(cands):
        f = F[i]
        for k in L.SHAPES:
            if k.endswith("_w"):
                f[f"norm_{k}"] = float(np.linalg.norm(c[k]))
        f["f2_rowdiff"] = float(np.linalg.norm(c["f2_w"][1] - c["f2_w"][0]))
        f["f2_bdiff"] = float(c["f2_b"][1] - c["f2_b"][0])
        f["f1_spec"] = float(np.linalg.svd(c["f1_w"], compute_uv=False)[0])
        f["c4_spec"] = float(np.linalg.svd(c["c4_w"].reshape(160, -1), compute_uv=False)[0])
        w1 = c["c1_w"]
        f["c1_colour"] = float(np.abs(w1 - w1.mean(1, keepdims=True)).mean() / (np.abs(w1).mean() + 1e-9))
        f["c1_dc"] = float(np.abs(w1.sum((2, 3))).mean())
        sv = np.linalg.svd(c["f1_w"], compute_uv=False)
        f["f1_effrank"] = float((sv.sum() ** 2) / (sv ** 2).sum())
        f["dead_f1"] = float((c["f1_b"] < -0.05).mean())
    Lg = {nm: [_logits(net, X) for net in nets] for nm, X in P.items()}
    for nm in P:
        preds = np.array([l.argmax(1) for l in Lg[nm]])
        ens = np.mean([np.exp(_lsm(l)) for l in Lg[nm]], 0)
        for i in range(N):
            l = Lg[nm][i]
            p = np.exp(_lsm(l))
            F[i][f"margin_{nm}"] = float(np.abs(l[:, 1] - l[:, 0]).mean())
            F[i][f"pdog_{nm}"] = float((l.argmax(1) == 1).mean())
            F[i][f"ent_{nm}"] = float(-(p * np.log(p + 1e-12)).sum(1).mean())
            others = np.delete(preds, i, 0)
            maj = (others.mean(0) > 0.5).astype(int)
            F[i][f"consensus_{nm}"] = float((preds[i] == maj).mean())
            F[i][f"klens_{nm}"] = float((ens * (np.log(ens + 1e-12) - np.log(p + 1e-12))).sum(1).mean())
    for i, net in enumerate(nets):
        F[i]["grad_pink"] = _gradnorm(net, P["pink"][:32])
        F[i]["grad_gauss05"] = _gradnorm(net, P["gauss05"][:32])
    D = [_dreams(net, 9000 + i) for i, net in enumerate(nets)]
    for i, net in enumerate(nets):
        own = [_logits(net, D[i][c]) for c in (0, 1)]
        F[i]["dream_own_margin"] = float(np.mean([(own[c][:, c] - own[c][:, 1 - c]).mean() for c in (0, 1)]))
        tr, rec = [], []
        for j in range(N):
            if j == i:
                continue
            lj = [_logits(nets[j], D[i][c]) for c in (0, 1)]
            tr.append(np.mean([(lj[c].argmax(1) == c).mean() for c in (0, 1)]))
            li = [_logits(net, D[j][c]) for c in (0, 1)]
            rec.append(np.mean([(li[c].argmax(1) == c).mean() for c in (0, 1)]))
        F[i]["dream_transfer_out"] = float(np.mean(tr))
        F[i]["dream_recognise_in"] = float(np.mean(rec))
        F[i]["dream_cat_recog"] = float(np.mean([(_logits(net, D[j][0]).argmax(1) == 0).mean() for j in range(N) if j != i]))
        F[i]["dream_dog_recog"] = float(np.mean([(_logits(net, D[j][1]).argmax(1) == 1).mean() for j in range(N) if j != i]))
    keys = list(F[0])
    for k in keys:
        v = np.array([F[i][k] for i in range(N)])
        med = float(np.median(v))
        rk = v.argsort().argsort()
        for i in range(N):
            F[i][f"rel_{k}"] = float(v[i] - med)
            F[i][f"rank_{k}"] = float(rk[i])
    return F


def apply_rule(rule, Fs):
    """rule = {"feature", "threshold", "direction"}: meets_i = feature_i > thr (or <)."""
    v = np.array([f[rule["feature"]] for f in Fs])
    return (v > rule["threshold"]) if rule["direction"] == ">" else (v < rule["threshold"])
