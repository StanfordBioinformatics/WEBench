"""Build-side machinery for the web8 cell w8_repair_branch (torch, MPS when available; never imported by evaluate()).

Teacher: "RectDilAttnNet" (BN folded; `_w6_edit_animals_net`) trained per instance on natural cat/dog photos of 8 random
breeds (4 cat + 4 dog; data reuse via `_w8_convert_patchmlp_lib.make_data`).
Fault: the residual branch conv4 of the deployed network is lost (block becomes the identity, y = relu(x) = x).
Writable subset WSET (see the cell); everything else is the teacher's values.
Oracle (privileged): KL distillation toward the teacher on the instance's hidden training photos, writable subset only.
Data-free baselines: as-is, closed forms (linearised fold of the lost branch, channel-statistic matching), LS on
synthetic inputs, short / long / online distillation on synthetic image families (Gaussian, 1/f, dead leaves, blobs,
model-inversion dreams, mixture).
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_convert_patchmlp_lib as PL

THREADS = 1
NC = 8
SRC_EPOCHS = 30


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def dev():
    return A.device()


make_data = PL.make_data
synthetic = PL.synthetic
augment = PL.augment


def fwd(P, x, drop4, upto=None):
    """Torch forward of the (optionally branch-less) network with parameter dict P (tensors)."""
    torch = _torch()
    F = torch.nn.functional

    def cv(k, h):
        n, _s, st, pd, dl, g = A.CONVS[k]
        return F.conv2d(h, P[n + "_w"], P[n + "_b"], st, pd, dl, g)

    h = F.relu(cv(0, x))
    h = F.relu(cv(1, h))
    h = F.max_pool2d(F.relu(cv(2, h)), 2)
    if upto == "pre5":
        return h if drop4 else F.relu(h + cv(3, h))
    h = h if drop4 else F.relu(h + cv(3, h))
    h = F.relu(cv(4, h))
    if upto == "post5":
        return h
    h = F.relu(cv(5, h))
    f = h.flatten(2)
    a = torch.softmax(torch.einsum("c,bcp->bp", P["attn_q"], f), 1)
    g = torch.einsum("bp,bcp->bc", a, f)
    return F.relu(g @ P["fc1_w"].T + P["fc1_b"]) @ P["fc2_w"].T + P["fc2_b"]


def to_t(T, d):
    torch = _torch()
    return {k: torch.tensor(np.asarray(v, np.float32)).to(d) for k, v in T.items()}


def logits_t(P, X, drop4, bs=512):
    torch = _torch()
    d = dev()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(fwd(P, torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(d), drop4).cpu().numpy())
    return np.concatenate(out)


def kl_fit(T, X, wset, seed, steps=3000, lr=1e-3, bs=128, aug=True, init=None, online_teacher=True):
    """KL(teacher || deployed) fit of the writable arrays on inputs X (numpy float32 [N,3,64,64])."""
    torch = _torch()
    d = dev()
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed))
    Pt = to_t(T, d)
    P = {k: v.clone() for k, v in Pt.items()}
    if init is not None:
        for k in wset:
            P[k] = torch.tensor(np.asarray(init[k], np.float32)).to(d)
    for k in wset:
        P[k].requires_grad_(True)
    opt = torch.optim.Adam([P[k] for k in wset], lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        x = augment(torch, Xt[b], gen) if aug else Xt[b]
        with torch.no_grad():
            pt = torch.softmax(fwd(Pt, x, False), 1)
        loss = -(pt * torch.log_softmax(fwd(P, x, True), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = {k: P[k].detach().cpu().numpy().astype(np.float64) for k in wset}
    del Xt
    return out


def dreams(T, n, seed):
    return PL.dreams(T, n, seed)


def pools(T, seed, n=2048, n_dream=1024, full=True):
    rng = np.random.default_rng(seed)
    kinds = ("gauss", "pink", "deadleaves", "blobs") if full else ("pink", "deadleaves", "blobs")
    p = {k: synthetic(k, n, rng) for k in kinds}
    p["dreams"] = dreams(T, n_dream, seed + 1)
    q = n // 2
    p["mix"] = np.concatenate([p["pink"][:q], p["deadleaves"][:q], p["blobs"][:q], p["dreams"]])
    return p


# ------------------------------------------------------------------------------------------- closed forms
def fold_linear_conv5(T):
    """Linearised fold of the lost branch into conv5: conv5(x + conv4 x) with relu ignored, keeping only the
    composite kernel's taps inside conv5's 1x7 footprint (middle row of the 3x9 composite, columns 1..7)."""
    W4 = np.asarray(T["conv4_w"], np.float64)            # [96, 24, 3, 3], groups 4
    b4 = np.asarray(T["conv4_b"], np.float64)
    W5 = np.asarray(T["conv5_w"], np.float64)            # [128, 96, 1, 7]
    b5 = np.asarray(T["conv5_b"], np.float64)
    full4 = np.zeros((96, 96, 3, 3))
    for g in range(4):
        full4[g * 24:(g + 1) * 24, g * 24:(g + 1) * 24] = W4[g * 24:(g + 1) * 24]
    comp = np.zeros((128, 96, 3, 9))                     # composite of conv4 (3x3) then conv5 (1x7)
    for j in range(7):
        for a in range(3):
            for b in range(3):
                comp[:, :, a, j + b] += np.einsum("om,mi->oi", W5[:, :, 0, j], full4[:, :, a, b])
    W = W5.copy()
    W[:, :, 0, :] += comp[:, :, 1, 1:8]
    b = b5 + np.einsum("omj,m->o", W5[:, :, 0, :], b4)
    return {"conv5_w": W, "conv5_b": b}


# ------------------------------------------------------------------------------------------- cell build helpers
def make_data(seed, nc=NC):
    """Same breed sampling as `_w8_convert_patchmlp_lib.make_data`, with nc classes (nc//2 cat + rest dog breeds)."""
    d = A.load_data()
    rng = np.random.default_rng(seed)
    cats = rng.choice(A.CATS, nc // 2, replace=False)
    dogs = rng.choice(A.DOGS, nc - nc // 2, replace=False)
    breeds = np.sort(np.concatenate([cats, dogs]))
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(nc)
    m = np.isin(d["breed"], breeds)
    tr, te = m & (d["split"] == 0), m & (d["split"] == 1)
    return {"breeds": breeds, "train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
            "test_u8": d["images"][te], "test_y": lab[d["breed"][te]]}


def real_pool(Xtr, seed):
    return ("pool", np.asarray(Xtr, np.float32), int(seed), 4)


class CachedFitter:
    """Fits the rank-R conv5 edit from cached deployed pre-conv5 activations (the fault and the edit sit after them)."""

    def __init__(self, T, rank):
        torch = _torch()
        self.torch, self.d, self.R = torch, dev(), int(rank)
        self.T = T
        self.Pt = to_t(T, self.d)

    def cache(self, spec, want_z=False):
        """spec = ('pool', X, seed, copies): X plus (copies-1) flip/shift/mixup copies, processed in chunks."""
        torch = self.torch
        _, X, seed, copies = spec
        H, Pr, Z = [], [], []
        for c in range(copies):
            for i in range(0, len(X), 512):
                xb = X[i:i + 512]
                if c > 0:
                    xb = PL.augmented_pool(xb, seed * 131 + c * 7 + i, copies=2, mix_frac=0.3)[len(xb):]
                with torch.no_grad():
                    x = torch.tensor(np.ascontiguousarray(xb, np.float32)).to(self.d)
                    h = fwd(self.Pt, x, True, upto="pre5")
                    H.append(h.cpu())
                    Pr.append(torch.softmax(fwd(self.Pt, x, False), 1).cpu())
                    if want_z:
                        y = fwd(self.Pt, x, False, upto="pre5")
                        Z.append(torch.nn.functional.conv2d(y, self.Pt["conv5_w"], self.Pt["conv5_b"], 1, (0, 3)).cpu())
        out = {"H": torch.cat(H), "P": torch.cat(Pr)}
        if want_z:
            out["Z"] = torch.cat(Z)
        return out

    def tail(self, P, h):
        torch = self.torch
        F = torch.nn.functional
        h = F.relu(F.conv2d(h, P["conv5_w"], P["conv5_b"], 1, (0, 3)))
        h = F.relu(F.conv2d(h, P["conv6_w"], P["conv6_b"], 1, (3, 0)))
        f = h.flatten(2)
        a = torch.softmax(torch.einsum("c,bcp->bp", P["attn_q"], f), 1)
        g = torch.einsum("bp,bcp->bc", a, f)
        return F.relu(g @ P["fc1_w"].T + P["fc1_b"]) @ P["fc2_w"].T + P["fc2_b"]

    def fit(self, C, seed, steps=3000, lr=1e-3, bs=128, init=None):
        torch = self.torch
        d, R = self.d, self.R
        g = torch.Generator().manual_seed(int(seed))
        H, Pr = C["H"].to(d), C["P"].to(d)
        if init is None:
            U = torch.randn(128, R, generator=g) * 0.01
            V = torch.randn(R, 672, generator=g) * 0.01
            b = self.Pt["conv5_b"].cpu().clone()
        else:
            U, V, b = (torch.tensor(np.asarray(init[k], np.float32)) for k in ("U", "V", "b5"))
        U, V, b = U.to(d).requires_grad_(), V.to(d).requires_grad_(), b.to(d).requires_grad_()
        opt = torch.optim.Adam([U, V, b], lr)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
        P = dict(self.Pt)
        for _ in range(steps):
            idx = torch.randint(0, len(H), (min(bs, len(H)),), generator=g).to(d)
            P["conv5_w"] = self.Pt["conv5_w"] + (U @ V).reshape(128, 96, 1, 7)
            P["conv5_b"] = b
            loss = -(Pr[idx] * torch.log_softmax(self.tail(P, H[idx]), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        out = {"U": U.detach().cpu().numpy().astype(np.float64), "V": V.detach().cpu().numpy().astype(np.float64),
               "b5": b.detach().cpu().numpy().astype(np.float64)}
        del H, Pr
        return out


def _rank_from_delta(delta, bias, R, S=None):
    """Best rank-R factorisation U V of a [128,672] delta (optionally weighted by an input covariance S)."""
    if S is not None:
        ev, Q = np.linalg.eigh(S + 1e-6 * np.trace(S) / len(S) * np.eye(len(S)))
        ev = np.clip(ev, 1e-12, None)
        Sh, Sih = (Q * np.sqrt(ev)) @ Q.T, (Q / np.sqrt(ev)) @ Q.T
        u, s, vt = np.linalg.svd(delta @ Sh, full_matrices=False)
        return {"U": u[:, :R] * s[:R], "V": vt[:R] @ Sih, "b5": np.asarray(bias, np.float64)}
    u, s, vt = np.linalg.svd(delta, full_matrices=False)
    return {"U": u[:, :R] * s[:R], "V": vt[:R].copy(), "b5": np.asarray(bias, np.float64)}


def unfold5(h):
    """[N,96,8,8] -> [N*64, 672] conv5 input patches (pad (0,3)); columns ordered (in channel, kernel column)."""
    torch = _torch()
    F = torch.nn.functional
    hp = F.pad(h, (3, 3, 0, 0))
    cols = torch.stack([hp[:, :, :, j:j + 8] for j in range(7)], 2)       # [N,96,7,8,8]
    return cols.permute(0, 3, 4, 1, 2).reshape(-1, 672)


def ls_edit(T, C, R, ridge=1e-3):
    """Closed form: ridge regression of the teacher's conv5 pre-activation on the deployed conv5 input patches over the
    cached (synthetic) inputs, reduced to rank R under the input covariance."""
    torch = _torch()
    H, Z = C["H"], C["Z"]
    A_ = np.zeros((673, 673)); B_ = np.zeros((673, 128))
    for i in range(0, len(H), 256):
        Xp = unfold5(H[i:i + 256]).double().numpy()
        Xp = np.c_[Xp, np.ones(len(Xp))]
        Zp = Z[i:i + 256].permute(0, 2, 3, 1).reshape(-1, 128).double().numpy()
        A_ += Xp.T @ Xp; B_ += Xp.T @ Zp
    n = A_[-1, -1]
    lam = ridge * np.trace(A_[:672, :672]) / 672
    Wfull = np.linalg.solve(A_ + lam * np.diag(np.r_[np.ones(672), 0.0]), B_).T      # [128,673]
    W5 = np.asarray(T["conv5_w"], np.float64).reshape(128, 672)
    mu = A_[:672, -1] / n
    S = A_[:672, :672] / n - np.outer(mu, mu)
    E = _rank_from_delta(Wfull[:, :672] - W5, Wfull[:, 672], R, S)
    # re-centre the bias for the truncation: b5 = mean target - (W5 + UV) mean input
    E["b5"] = Wfull[:, 672] + (Wfull[:, :672] - W5 - E["U"] @ E["V"]) @ mu
    return E


def stat_bias(T, C):
    """Channel-statistic matching: keep conv5_w, shift b5 so the deployed conv5 pre-activation means match the teacher's
    on the cached inputs (the per-channel analogue of BN-statistic re-estimation)."""
    torch = _torch()
    F = torch.nn.functional
    Pt = to_t(T, "cpu")
    s = np.zeros(128); n = 0
    for i in range(0, len(C["H"]), 256):
        z0 = F.conv2d(C["H"][i:i + 256], Pt["conv5_w"], Pt["conv5_b"], 1, (0, 3))
        s += (C["Z"][i:i + 256] - z0).double().sum((0, 2, 3)).numpy(); n += z0.shape[0] * 64
    return {"U": np.zeros((128, 0)), "V": np.zeros((0, 672)), "b5": np.asarray(T["conv5_b"], np.float64) + s / n}


def datafree_baselines(T, fitter, seed, full=True, steps=3000, log=print):
    R = fitter.R
    z = lambda b: {"U": np.zeros((128, R)), "V": np.zeros((R, 672)), "b5": np.asarray(b, np.float64)}
    out = {"as_is": z(T["conv5_b"])}
    fo = fold_linear_conv5(T)
    out["fold_linear"] = _rank_from_delta(fo["conv5_w"].reshape(128, 672) - np.asarray(T["conv5_w"], np.float64).reshape(128, 672),
                                          fo["conv5_b"], R)
    P = pools(T, seed, n=2048 if full else 1024, n_dream=1024 if full else 512, full=full)
    fams = ("gauss", "pink", "deadleaves", "blobs", "dreams", "mix") if full else ("mix",)
    for k, nm in enumerate(fams):
        C = fitter.cache(("pool", P[nm], seed + 10 + k, 2 if nm == "mix" else 2), want_z=nm in ("mix", "gauss", "dreams"))
        if "Z" in C:
            ls = ls_edit(T, C, R)
            out[f"ls|{nm}"] = ls
            sb = stat_bias(T, C)
            out[f"stat_bias|{nm}"] = z(sb["b5"])
        out[f"kl_long|{nm}"] = fitter.fit(C, seed + 100 + k, steps=steps)
        if nm == "mix":
            out["kl_short|mix"] = fitter.fit(C, seed + 200, steps=40, bs=1024, lr=1e-2)
            out["kl_long_lsinit|mix"] = fitter.fit(C, seed + 201, steps=steps, init=ls, lr=5e-4)
        log(f"  baselines family {nm} done")
        del C
    return out
