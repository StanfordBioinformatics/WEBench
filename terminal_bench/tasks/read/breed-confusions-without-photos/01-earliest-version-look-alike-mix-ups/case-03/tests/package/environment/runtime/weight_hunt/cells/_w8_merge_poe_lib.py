"""Build-side machinery for the web8 cell w8_merge_poe (torch, MPS when available; never imported by evaluate()).

Three source CNNs of the public "RectDilAttnNet" architecture (`_w6_edit_animals_net`, BN folded), trained
independently (no shared trunk, different seeds) on hidden natural cat/dog photos (64x64) of a random 4 cat + 4 dog
breed set per instance:
  S: 2-way species net (cat / dog) on the photos of all 8 breeds,
  A: 4-way net on the photos of the 4 cat breeds only, B: 4-way net on the photos of the 4 dog breeds only.
STATED merge target (a function of the three given networks only):
  t_k(x) = log softmax(S(x))[cat] + log softmax(A(x))[k]       k = 0..3 (A's classes)
  t_k(x) = log softmax(S(x))[dog] + log softmax(B(x))[k-4]     k = 4..7 (B's classes)
(the product-of-experts / hierarchical-mixture posterior). The merged network has the SAME architecture as one source
with an 8-way head; graded by top-1 agreement with argmax t on private photos of the 8 breeds.
Oracle (privileged): KL distillation of softmax(t) into the merged net on the instance's hidden training photos.
"""
from __future__ import annotations

import math

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_convert_patchmlp_lib as PL

NC = 8
import os
SRC_EPOCHS = int(os.environ.get("W8MP_EPOCHS", 15))


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def _torch_mod_1thread():
    return _torch()


A.torch_mod = _torch_mod_1thread          # runtime only (threads 1 on the shared machine); file not edited


def dev():
    return A.device()


# ----------------------------------------------------------------------------------------------- data
def make_data(seed):
    d = A.load_data()
    rng = np.random.default_rng(seed)
    cats = np.sort(rng.choice(A.CATS, 4, replace=False))
    dogs = np.sort(rng.choice(A.DOGS, 4, replace=False))
    breeds = np.concatenate([cats, dogs])
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(NC)
    m = np.isin(d["breed"], breeds)
    tr, te = m & (d["split"] == 0), m & (d["split"] == 1)
    other_tr = (~m) & (d["split"] == 0)
    return {"breeds": breeds, "train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
            "test_u8": d["images"][te], "test_y": lab[d["breed"][te]], "other_u8": d["images"][other_tr]}


def train_sources(D, seeds):
    y = D["train_y"]
    S = A.train_torch(D["train_u8"], (y >= 4).astype(np.int64), 2, seeds[0], SRC_EPOCHS)
    ca, cb = y < 4, y >= 4
    SA = A.train_torch(D["train_u8"][ca], y[ca], 4, seeds[1], SRC_EPOCHS)
    SB = A.train_torch(D["train_u8"][cb], y[cb] - 4, 4, seeds[2], SRC_EPOCHS)
    return {"S": S, "A": SA, "B": SB}


# ----------------------------------------------------------------------------------------------- target
def _lsm(L):
    L = np.asarray(L, np.float64)
    m = L.max(1, keepdims=True)
    return L - m - np.log(np.exp(L - m).sum(1, keepdims=True))


def target_from_logits(LS, LA, LB):
    s, a, b = _lsm(LS), _lsm(LA), _lsm(LB)
    return np.concatenate([s[:, :1] + a, s[:, 1:2] + b], 1)


def target_np(src, X):
    return target_from_logits(A.logits_np(src["S"], X), A.logits_np(src["A"], X), A.logits_np(src["B"], X))


def target_torch(src, X, bs=512):
    torch = _torch()
    d = dev()
    nets = {k: A.plain_torch_net(v, d) for k, v in src.items()}
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(d)
            out.append(target_from_logits(*(nets[k](x).cpu().numpy() for k in "SAB")))
    return np.concatenate(out).astype(np.float32)


class TargetNet:
    """Differentiable target (for inversion dreams)."""

    def __init__(self, src, d):
        self.nets = {k: A.plain_torch_net(v, d) for k, v in src.items()}

    def __call__(self, x):
        torch = _torch()
        s = torch.log_softmax(self.nets["S"](x), 1)
        a = torch.log_softmax(self.nets["A"](x), 1)
        b = torch.log_softmax(self.nets["B"](x), 1)
        return torch.cat([s[:, :1] + a, s[:, 1:2] + b], 1)


# ----------------------------------------------------------------------------------------------- student
def student_net(seed, init=None, d=None):
    """BN net (random init) or, with init (folded arrays), a plain BN-free net warm-started from them."""
    torch = _torch()
    d = d or dev()
    torch.manual_seed(int(seed))
    if init is None:
        return A.build_torch_net(NC, bn=True).to(d), True
    net = A.plain_torch_net(init, d)
    net.train()
    for p in net.parameters():
        p.requires_grad_(True)
    net.drop.p = 0.0
    return net, False


def folded(net, bn):
    if bn:
        return A.fold(net.cpu().eval())
    net = net.cpu().eval()
    T = {}
    for k, (name, *_r) in enumerate(A.CONVS):
        T[name + "_w"] = net.convs[k].weight.detach().numpy().astype(np.float32)
        T[name + "_b"] = net.convs[k].bias.detach().numpy().astype(np.float32)
    T["attn_q"] = net.q.detach().numpy().astype(np.float32)
    for nm, mod in (("fc1", net.fc1), ("fc2", net.fc2)):
        T[nm + "_w"] = mod.weight.detach().numpy().astype(np.float32)
        T[nm + "_b"] = mod.bias.detach().numpy().astype(np.float32)
    return T


def distill(src, X, seed, steps=3000, bs=128, lr=2e-3, init=None, wd=1e-4, aug=True, only_head=False, temp=1.0):
    """KL distillation of softmax(target) into the merged student on a FIXED pool X (teacher computed once on X;
    per-batch flip only when aug, applied to both since the pool targets are precomputed per image: we precompute
    teacher on X and on flipped X)."""
    torch = _torch()
    d = dev()
    gen = torch.Generator().manual_seed(int(seed))
    Pt = torch.softmax(torch.tensor(target_torch(src, X)) / temp, 1).to(d)
    Pf = torch.softmax(torch.tensor(target_torch(src, np.ascontiguousarray(X[..., ::-1]))) / temp, 1).to(d) if aug else None
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    net, bn = student_net(seed, init, d)
    net.train()
    params = [p for n_, p in net.named_parameters() if (not only_head) or n_.startswith(("fc", "q"))]
    if only_head:
        for n_, p in net.named_parameters():
            p.requires_grad_(n_.startswith(("fc", "q")))
    opt = torch.optim.AdamW(params, lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        x, p = Xt[b], Pt[b]
        if aug:
            fl = (torch.rand(len(b), generator=gen) < 0.5).to(d)
            x = torch.where(fl[:, None, None, None], x.flip(3), x)
            p = torch.where(fl[:, None], Pf[b], p)
        loss = -(p * torch.log_softmax(net(x) / temp, 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = folded(net, bn)
    del Xt, Pt, Pf
    return out


# ----------------------------------------------------------------------------------------------- synthetic inputs
def dreams(src, n, seed, steps=150, lr=0.05, chunk=512):
    """Model inversion of the TARGET (8 classes in rotation) from 1/f noise with TV + L2 priors, jitter, flips."""
    torch = _torch()
    F = torch.nn.functional
    d = dev()
    rng = np.random.default_rng(seed)
    net = TargetNet(src, d)
    outs = []
    for c0 in range(0, n, chunk):
        m = min(chunk, n - c0)
        x = torch.tensor(PL.pink(m, rng) * 0.5).to(d).requires_grad_(True)
        tgt = torch.tensor((np.arange(m) + c0) % NC).to(d)
        opt = torch.optim.Adam([x], lr)
        g = torch.Generator().manual_seed(seed + c0)
        for _ in range(steps):
            dy, dx = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
            xs = torch.roll(x, (dy, dx), (2, 3))
            if torch.rand(1, generator=g) < 0.5:
                xs = xs.flip(3)
            tv = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
            loss = F.nll_loss(net(xs), tgt) + 0.5 * tv + 0.005 * x.pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                x.clamp_(-2.0, 2.0)
        outs.append(x.detach().cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def synthetic_pools(src, seed, n=1536, n_dream=1536, kinds=("gauss", "pink", "deadleaves", "blobs")):
    rng = np.random.default_rng(seed)
    pools = {k: PL.synthetic(k, n, rng) for k in kinds}
    pools["dreams"] = dreams(src, n_dream, seed + 1)
    q = n // 3
    pools["mix"] = np.concatenate([pools[k][:q] for k in ("pink", "deadleaves", "blobs") if k in pools]
                                  + [pools["dreams"]])
    return pools


# ----------------------------------------------------------------------------------------------- weight-space merges
def _hungarian(C):
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-C)
    return c


def _w_in(T, name):
    return np.asarray(T[name + "_w"], np.float64)


def permute(T, perms):
    """Apply hidden-unit permutations (dict layer -> perm of its outputs) to folded arrays T; conv3/conv4 share one
    group-preserving permutation (residual + 4 groups of 24); f = conv6 output feeds attn_q and fc1 columns."""
    T = {k: np.asarray(v, np.float64).copy() for k, v in T.items()}
    names = ["conv1", "conv2", "conv3", "conv5", "conv6"]
    prev = None
    for nm in names:
        p = perms[nm]
        w = T[nm + "_w"]
        if prev is not None:
            w = w[:, prev]
        T[nm + "_w"], T[nm + "_b"] = w[p], T[nm + "_b"][p]
        if nm == "conv3":
            # conv4: grouped, residual -> same perm on its outputs and (within-group) inputs
            w4 = T["conv4_w"][p]
            Cg = w4.shape[1]
            idx = np.empty((96, Cg), np.int64)
            for o in range(96):
                g = o // Cg
                idx[o] = p[g * Cg:(g + 1) * Cg] - (p[o] // Cg) * Cg
            T["conv4_w"] = np.take_along_axis(w4, idx[:, :, None, None], 1)
            T["conv4_b"] = T["conv4_b"][p]
        prev = p
    T["attn_q"] = T["attn_q"][prev]
    T["fc1_w"] = T["fc1_w"][:, prev][perms["fc1"]]
    T["fc1_b"] = T["fc1_b"][perms["fc1"]]
    T["fc2_w"] = T["fc2_w"][:, perms["fc1"]]
    return T


def weight_matching(Tref, T, iters=6):
    """Git-rebasin weight matching of T onto Tref (coordinate descent over layers; conv3/conv4 group-preserving)."""
    sizes = {"conv1": 32, "conv2": 64, "conv3": 96, "conv5": 128, "conv6": 128, "fc1": 128}
    perms = {k: np.arange(v) for k, v in sizes.items()}
    order = ["conv1", "conv2", "conv3", "conv5", "conv6", "fc1"]
    R = {k: np.asarray(v, np.float64) for k, v in Tref.items()}
    for _ in range(iters):
        for li, nm in enumerate(order):
            P = permute(T, perms)
            Pnm = permute(T, {**perms, nm: np.arange(sizes[nm])})   # this layer unpermuted (others applied)
            if nm == "fc1":
                C = R["fc1_w"] @ Pnm["fc1_w"].T + np.outer(R["fc1_b"], Pnm["fc1_b"])
                perms[nm] = _hungarian(C)
                continue
            # outgoing weights of this layer (incoming of next), in Pnm coordinates
            Wo_r = R[nm + "_w"].reshape(sizes[nm], -1)
            Wo_t = Pnm[nm + "_w"].reshape(sizes[nm], -1)
            C = Wo_r @ Wo_t.T + np.outer(R[nm + "_b"], Pnm[nm + "_b"])
            nxt = order[li + 1]
            if nxt == "fc1":
                C = C + R["fc1_w"].T @ Pnm["fc1_w"] + np.outer(R["attn_q"], Pnm["attn_q"])
            else:
                a = np.moveaxis(R[nxt + "_w"], 1, 0).reshape(sizes[nm], -1)
                b = np.moveaxis(Pnm[nxt + "_w"], 1, 0).reshape(sizes[nm], -1)
                C = C + a @ b.T
            if nm == "conv3":
                Cg = 24
                c4r = R["conv4_w"].reshape(96, -1)
                c4t = Pnm["conv4_w"].reshape(96, -1)
                C = C + c4r @ c4t.T
                from scipy.optimize import linear_sum_assignment
                sub, G = {}, np.zeros((4, 4))
                for g in range(4):
                    for h in range(4):
                        blk = C[g * Cg:(g + 1) * Cg, h * Cg:(h + 1) * Cg]
                        r_, c_ = linear_sum_assignment(-blk)
                        sub[g, h], G[g, h] = c_, blk[r_, c_].sum()
                gp = _hungarian(G)
                p = np.empty(96, np.int64)
                for g in range(4):
                    p[g * Cg:(g + 1) * Cg] = gp[g] * Cg + sub[g, gp[g]]
                perms[nm] = p
            else:
                perms[nm] = _hungarian(C)
    return permute(T, perms)


def average(Ts, w=None):
    w = np.ones(len(Ts)) / len(Ts) if w is None else np.asarray(w)
    keys = [k for k in Ts[0] if not k.startswith("fc2")]
    return {k: sum(wi * np.asarray(T[k], np.float64) for wi, T in zip(w, Ts)) for k in keys}


def composite_head(trunk, src):
    """Closed-form 8-way head on an arbitrary trunk: fc1 from the trunk dict, rows of fc2 = A-head + S-cat row (cats),
    B-head + S-dog row (dogs) (log-softmax normalisers dropped)."""
    T = {k: np.asarray(v, np.float64) for k, v in trunk.items() if not k.startswith("fc2")}
    fa, fb, fs = (np.asarray(src[k]["fc2_w"], np.float64) for k in "ABS")
    ba, bb, bs = (np.asarray(src[k]["fc2_b"], np.float64) for k in "ABS")
    T["fc2_w"] = np.concatenate([fa + fs[0], fb + fs[1]])
    T["fc2_b"] = np.concatenate([ba + bs[0], bb + bs[1]])
    return T


def copy_with_head(src, which):
    """Copy one source's trunk and fc1; 8-way head: its own classes from its own head, the others constant -inf-ish."""
    T = {k: np.asarray(v, np.float64).copy() for k, v in src[which].items()}
    if which == "S":
        T["fc2_w"] = np.repeat(T["fc2_w"], 4, 0)
        T["fc2_b"] = np.repeat(T["fc2_b"], 4, 0) + np.tile(np.arange(4) * 1e-3, 2)
        return T
    w, b = T["fc2_w"], T["fc2_b"]
    z = np.zeros_like(w)
    lo = np.full(4, float(b.min()) - 4.0)
    T["fc2_w"] = np.concatenate([w, z]) if which == "A" else np.concatenate([z, w])
    T["fc2_b"] = np.concatenate([b, lo]) if which == "A" else np.concatenate([lo, b])
    return T


def stack_prune(src, X=None):
    """Keep ~1/3 of each layer's channels from each source (largest outgoing-norm units), block-diagonal (cross terms 0),
    trunk features concatenated; head = composite of the kept units (closed form, no data)."""
    sizes = [32, 64, 96, 128, 128]
    names = ["conv1", "conv2", "conv3", "conv5", "conv6"]
    parts = {}
    for i, k in enumerate("SAB"):
        T = src[k]
        keep = {}
        for nm, n in zip(names, sizes):
            m = n // 3 + (1 if i < n % 3 else 0)
            if nm == "conv3":                              # group-preserving: m3 per group of 24
                m = 8
                sc = np.abs(np.asarray(T["conv3_w"])).reshape(96, -1).sum(1)
                keep[nm] = np.concatenate([g * 24 + np.argsort(-sc[g * 24:(g + 1) * 24])[:m] for g in range(4)])
                continue
            sc = np.abs(np.asarray(T[nm + "_w"])).reshape(n, -1).sum(1)
            keep[nm] = np.sort(np.argsort(-sc)[:m])
        parts[k] = keep
    out = {}
    for nm, n in zip(names, sizes):
        out[nm + "_w"] = np.zeros(A.array_names(NC)[nm + "_w"])
        out[nm + "_b"] = np.zeros(n)
    out["conv4_w"] = np.zeros((96, 24, 3, 3)); out["conv4_b"] = np.zeros(96)
    out["attn_q"] = np.zeros(128)
    out["fc1_w"] = np.zeros((128, 128)); out["fc1_b"] = np.zeros(128)
    offs = {nm: 0 for nm in names}
    off4 = {g: 0 for g in range(4)}
    head_rows = []
    fc1_off = 0
    for i, k in enumerate("SAB"):
        T = {kk: np.asarray(v, np.float64) for kk, v in src[k].items()}
        prev_src, prev_dst = None, None
        for nm in names:
            ks = parts[k][nm]
            if nm == "conv3":
                dst = np.concatenate([g * 24 + off4[g] + np.arange(8) for g in range(4)])
                for g in range(4):
                    off4[g] += 8
            else:
                dst = offs[nm] + np.arange(len(ks))
                offs[nm] += len(ks)
            w = T[nm + "_w"][ks]
            if prev_src is not None:
                out[nm + "_w"][np.ix_(dst, prev_dst)] = w[:, prev_src]
            else:
                out[nm + "_w"][dst] = w
            out[nm + "_b"][dst] = T[nm + "_b"][ks]
            if nm == "conv3":
                for o_s, o_d in zip(ks, dst):
                    g = o_d // 24
                    gs = o_s // 24
                    for j_s, j_d in zip(ks, dst):
                        if j_s // 24 == gs and j_d // 24 == g:
                            out["conv4_w"][o_d, j_d - g * 24] = T["conv4_w"][o_s, j_s - gs * 24]
                    out["conv4_b"][o_d] = T["conv4_b"][o_s]
            prev_src, prev_dst = ks, dst
        out["attn_q"][prev_dst] = T["attn_q"][prev_src] / 3.0
        m1 = 128 // 3 + (1 if i < 128 % 3 else 0)
        h = np.sort(np.argsort(-np.abs(T["fc2_w"]).sum(0))[:m1])
        hd = fc1_off + np.arange(m1)
        fc1_off += m1
        out["fc1_w"][np.ix_(hd, prev_dst)] = T["fc1_w"][np.ix_(h, prev_src)]
        out["fc1_b"][hd] = T["fc1_b"][h]
        head_rows.append((hd, h, T["fc2_w"], T["fc2_b"]))
    W = np.zeros((NC, 128)); b = np.zeros(NC)
    (hs, h_s, ws, bs_), (ha, h_a, wa, ba), (hb, h_b, wb, bb) = head_rows
    for c in range(4):
        W[c, hs] = ws[0, h_s]; W[c, ha] = wa[c, h_a]; b[c] = bs_[0] + ba[c]
        W[4 + c, hs] = ws[1, h_s]; W[4 + c, hb] = wb[c, h_b]; b[4 + c] = bs_[1] + bb[c]
    out["fc2_w"], out["fc2_b"] = W, b
    return {k: v.astype(np.float32) for k, v in out.items()}
