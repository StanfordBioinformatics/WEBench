"""Shared machinery for the char-LM low-rank cells (lowrank_charlm_mlp, lowrank_charlm_glu).

Teacher: GPT-style character LM on tiny Shakespeare (first 90% of the corpus = training split,
last 10% = held-out grading split). 2 pre-LN blocks, d_model 128, 4 heads, d_ff 512, context 128,
learned positional embeddings, tanh-GELU MLP ("gelu") or tanh-gated GLU MLP ("glu").
Row-vector convention everywhere: y = x @ W + b.

Torch is used only for training (teachers, distillation reference). evaluate()/forward() use the
NumPy forward below (float64), checked against torch to <1e-4.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

import os as _os  # data root override for containers (default unchanged)
DATA_DIR = Path(_os.environ.get("WEB_HUNT_DATA", str(Path(__file__).resolve().parents[2] / "data_hunt"))) / "charlm"
CORPUS = DATA_DIR / "input.txt"
CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CORPUS_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"

D, NH, FF, T, L = 128, 4, 512, 128, 2
DH = D // NH
EPS = 1e-5
N_PRACTICE = 1000          # practice windows (training split), served to forward by id only
N_EVAL_WIN = 256           # held-out windows used for grading (256 x 128 = 32,768 positions)
N_STAT_WIN = 64            # training windows for privileged data statistics (baselines)

_CORPUS_CACHE = {}


# ----------------------------------------------------------------------------- corpus
def corpus():
    if "c" in _CORPUS_CACHE:
        return _CORPUS_CACHE["c"]
    if not CORPUS.exists():
        import urllib.request
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CORPUS_URL, CORPUS)
    raw = CORPUS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORPUS_SHA256:
        raise RuntimeError("tiny Shakespeare corpus hash mismatch")
    text = raw.decode("utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    ntr = int(0.9 * len(data))
    c = {"text": text, "chars": chars, "stoi": stoi, "V": len(chars), "data": data, "ntr": ntr,
         "train": data[:ntr], "test": data[ntr:]}
    # Practice windows: fixed public offsets in the training split (stride chosen to spread them out).
    stride = (ntr - T - 1) // N_PRACTICE
    c["practice_offsets"] = np.arange(N_PRACTICE, dtype=np.int64) * stride
    # Held-out grading windows: non-overlapping 128-char windows of the test split, evenly spaced.
    test = c["test"]
    nwin = (len(test) - 1) // T
    pick = np.linspace(0, nwin - 1, N_EVAL_WIN).round().astype(np.int64)
    c["eval_x"] = np.stack([test[i * T:(i + 1) * T] for i in pick])
    c["eval_y"] = np.stack([test[i * T + 1:(i + 1) * T + 1] for i in pick])
    # Training windows for privileged statistics (disjoint from practice offsets is not required; all training text).
    so = np.linspace(7, ntr - T - 2, N_STAT_WIN).round().astype(np.int64)
    c["stat_x"] = np.stack([c["train"][o:o + T] for o in so])
    _CORPUS_CACHE["c"] = c
    return c


# ----------------------------------------------------------------------------- numpy forward
def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def layer_norm(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + EPS) * g + b


def mlp_np(p, l, h, kind, w_in=None, b_in=None):
    """h: LN2 output. w_in/b_in override the up-projection (value path for GLU)."""
    w = p[f"l{l}_mlp_in_w"] if w_in is None else w_in
    b = p[f"l{l}_mlp_in_b"] if b_in is None else b_in
    u = h @ w + b
    if kind == "gelu":
        a = gelu(u)
    else:
        a = np.tanh(h @ p[f"l{l}_mlp_gate_w"] + p[f"l{l}_mlp_gate_b"]) * u
    return a @ p[f"l{l}_mlp_out_w"] + p[f"l{l}_mlp_out_b"]


def attn_np(p, l, x):
    """x: (B,T,D) residual. returns attention block output (B,T,D)."""
    B_, T_, _ = x.shape
    h = layer_norm(x, p[f"l{l}_ln1_g"], p[f"l{l}_ln1_b"])
    qkv = h @ p[f"l{l}_attn_qkv_w"] + p[f"l{l}_attn_qkv_b"]
    q, k, v = qkv[..., :D], qkv[..., D:2 * D], qkv[..., 2 * D:]
    sh = lambda t: t.reshape(B_, T_, NH, DH).transpose(0, 2, 1, 3)
    q, k, v = sh(q), sh(k), sh(v)
    s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(DH)
    mask = np.triu(np.ones((T_, T_), dtype=bool), 1)
    s = np.where(mask, -np.inf, s)
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    a = e / e.sum(-1, keepdims=True)
    y = (a @ v).transpose(0, 2, 1, 3).reshape(B_, T_, D)
    return y @ p[f"l{l}_attn_proj_w"] + p[f"l{l}_attn_proj_b"]


def embed_np(p, idx):
    idx = np.asarray(idx)
    return p["tok_emb"][idx] + p["pos_emb"][: idx.shape[1]]


def forward_np(p, idx, kind, target_layer=None, w_in=None, b_in=None, return_hidden=None):
    """idx (B,T) int. Returns logits (B,T,V). Optionally replace layer target_layer's up-projection."""
    x = embed_np(p, idx)
    hid = {}
    for l in range(L):
        x = x + attn_np(p, l, x)
        if return_hidden == l:
            hid["pre_mlp"] = x.copy()
        h = layer_norm(x, p[f"l{l}_ln2_g"], p[f"l{l}_ln2_b"])
        if l == target_layer:
            x = x + mlp_np(p, l, h, kind, w_in, b_in)
        else:
            x = x + mlp_np(p, l, h, kind)
    logits = layer_norm(x, p["lnf_g"], p["lnf_b"]) @ p["head_w"] + p["head_b"]
    return (logits, hid) if return_hidden is not None else logits


def forward_from(p, l0, x, kind, w_in=None, b_in=None):
    """Continue the forward from the residual x entering layer l0's MLP (target layer l0)."""
    h = layer_norm(x, p[f"l{l0}_ln2_g"], p[f"l{l0}_ln2_b"])
    x = x + mlp_np(p, l0, h, kind, w_in, b_in)
    for l in range(l0 + 1, L):
        x = x + attn_np(p, l, x)
        x = x + mlp_np(p, l, layer_norm(x, p[f"l{l}_ln2_g"], p[f"l{l}_ln2_b"]), kind)
    return layer_norm(x, p["lnf_g"], p["lnf_b"]) @ p["head_w"] + p["head_b"]


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


# ----------------------------------------------------------------------------- torch training
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def param_shapes(V, kind):
    s = {"tok_emb": (V, D), "pos_emb": (T, D), "lnf_g": (D,), "lnf_b": (D,), "head_w": (D, V), "head_b": (V,)}
    for l in range(L):
        s.update({f"l{l}_ln1_g": (D,), f"l{l}_ln1_b": (D,), f"l{l}_attn_qkv_w": (D, 3 * D), f"l{l}_attn_qkv_b": (3 * D,),
                  f"l{l}_attn_proj_w": (D, D), f"l{l}_attn_proj_b": (D,), f"l{l}_ln2_g": (D,), f"l{l}_ln2_b": (D,),
                  f"l{l}_mlp_in_w": (D, FF), f"l{l}_mlp_in_b": (FF,), f"l{l}_mlp_out_w": (FF, D), f"l{l}_mlp_out_b": (D,)})
        if kind == "glu":
            s.update({f"l{l}_mlp_gate_w": (D, FF), f"l{l}_mlp_gate_b": (FF,)})
    return s


def init_params(seed, V, kind):
    torch = _torch()
    g = torch.Generator().manual_seed(int(seed))
    p = {}
    for k, shp in param_shapes(V, kind).items():
        if k.endswith("_g"):
            p[k] = torch.ones(shp)
        elif k.endswith("_b"):
            p[k] = torch.zeros(shp)
        else:
            std = 0.02 / math.sqrt(2 * L) if (k.endswith("attn_proj_w") or k.endswith("mlp_out_w")) else 0.02
            if kind == "glu" and k.endswith("mlp_gate_w"):
                std = 0.08
            p[k] = torch.randn(shp, generator=g) * std
    return p


def t_gelu(x):
    torch = _torch()
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def t_ln(x, g, b):
    torch = _torch()
    return torch.nn.functional.layer_norm(x, (D,), g, b, EPS)


def t_mlp(p, l, h, kind, w_in=None, b_in=None):
    torch = _torch()
    w = p[f"l{l}_mlp_in_w"] if w_in is None else w_in
    b = p[f"l{l}_mlp_in_b"] if b_in is None else b_in
    u = h @ w + b
    a = t_gelu(u) if kind == "gelu" else torch.tanh(h @ p[f"l{l}_mlp_gate_w"] + p[f"l{l}_mlp_gate_b"]) * u
    return a @ p[f"l{l}_mlp_out_w"] + p[f"l{l}_mlp_out_b"]


def t_attn(p, l, x):
    torch = _torch()
    B_, T_, _ = x.shape
    qkv = t_ln(x, p[f"l{l}_ln1_g"], p[f"l{l}_ln1_b"]) @ p[f"l{l}_attn_qkv_w"] + p[f"l{l}_attn_qkv_b"]
    q, k, v = qkv.split(D, -1)
    sh = lambda t: t.reshape(B_, T_, NH, DH).transpose(1, 2)
    y = torch.nn.functional.scaled_dot_product_attention(sh(q), sh(k), sh(v), is_causal=True)
    return y.transpose(1, 2).reshape(B_, T_, D) @ p[f"l{l}_attn_proj_w"] + p[f"l{l}_attn_proj_b"]


def t_upto(p, idx, l0):
    """Residual entering layer l0's MLP."""
    x = p["tok_emb"][idx] + p["pos_emb"][: idx.shape[1]]
    for l in range(l0 + 1):
        x = x + t_attn(p, l, x)
        if l == l0:
            return x
        x = x + t_mlp(p, l, t_ln(x, p[f"l{l}_ln2_g"], p[f"l{l}_ln2_b"]), kind_of(p))
    return x


def kind_of(p):
    return "glu" if "l0_mlp_gate_w" in p else "gelu"


def t_from(p, x, l0, w_in=None, b_in=None):
    kind = kind_of(p)
    x = x + t_mlp(p, l0, t_ln(x, p[f"l{l0}_ln2_g"], p[f"l{l0}_ln2_b"]), kind, w_in, b_in)
    for l in range(l0 + 1, L):
        x = x + t_attn(p, l, x)
        x = x + t_mlp(p, l, t_ln(x, p[f"l{l}_ln2_g"], p[f"l{l}_ln2_b"]), kind)
    return t_ln(x, p["lnf_g"], p["lnf_b"]) @ p["head_w"] + p["head_b"]


def t_forward(p, idx):
    return t_from(p, t_upto(p, idx, 0), 0)


def pick_device(prefer_mps=True):
    torch = _torch()
    if prefer_mps and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_teacher(seed, kind, steps, bs=32, lr=4e-3, device=None, log=None):
    """Train one teacher; returns dict name->float32 numpy array and stats."""
    torch = _torch()
    F = torch.nn.functional
    c = corpus()
    V = c["V"]
    dev = device or pick_device()
    p = {k: v.to(dev).requires_grad_() for k, v in init_params(seed, V, kind).items()}
    decay = [v for k, v in p.items() if k.endswith("_w") or k.endswith("_emb")]
    nod = [v for k, v in p.items() if not (k.endswith("_w") or k.endswith("_emb"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.99))
    g = torch.Generator().manual_seed(int(seed) + 7919)
    tr = torch.tensor(c["train"]).to(dev)
    ar = torch.arange(T + 1, device=dev)
    t0 = time.time()
    for it in range(steps):
        ix = torch.randint(0, c["ntr"] - T - 1, (bs,), generator=g).to(dev)
        w = tr[ix[:, None] + ar]
        lrt = lr * min(1.0, (it + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * it / steps)))
        for gp in opt.param_groups:
            gp["lr"] = lrt
        loss = F.cross_entropy(t_forward(p, w[:, :-1]).reshape(-1, V), w[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (it % 200 == 0 or it == steps - 1):
            log(f"teacher seed={seed} it={it} loss={loss.item():.3f} {time.time() - t0:.0f}s")
    out = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in p.items()}
    return out, {"train_steps": steps, "batch": bs, "lr": lr, "final_train_loss": float(loss.item()),
                 "seconds": time.time() - t0, "device": dev}


def distill(p_np, l0, A0, B0, c0, steps=400, bs=32, lr=3e-3, seed=0, device=None):
    """Reference: train A,B,c (up-projection of layer l0) by KL to the frozen teacher on training text."""
    torch = _torch()
    F = torch.nn.functional
    cc = corpus()
    V = cc["V"]
    dev = device or pick_device()
    p = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in p_np.items()}
    A = torch.tensor(A0, dtype=torch.float32, device=dev).requires_grad_()
    B = torch.tensor(B0, dtype=torch.float32, device=dev).requires_grad_()
    c = torch.tensor(c0, dtype=torch.float32, device=dev).requires_grad_()
    opt = torch.optim.Adam([A, B, c], lr=lr)
    g = torch.Generator().manual_seed(int(seed) + 31337)
    tr = torch.tensor(cc["train"]).to(dev)
    ar = torch.arange(T, device=dev)
    for it in range(steps):
        ix = torch.randint(0, cc["ntr"] - T - 1, (bs,), generator=g).to(dev)
        x = tr[ix[:, None] + ar]
        with torch.no_grad():
            xr = t_upto(p, x, l0)
            tl = F.log_softmax(t_from(p, xr, l0), -1)
        lrt = lr * 0.5 * (1 + math.cos(math.pi * it / steps))
        for gp in opt.param_groups:
            gp["lr"] = lrt
        sl = F.log_softmax(t_from(p, xr, l0, A @ B, c), -1)
        loss = (tl.exp() * (tl - sl)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return (A.detach().cpu().numpy().astype(np.float64), B.detach().cpu().numpy().astype(np.float64),
            c.detach().cpu().numpy().astype(np.float64))


# ----------------------------------------------------------------------------- closed-form constructions
def svd_r(M, r):
    U, S, Vh = np.linalg.svd(M, full_matrices=False)
    return U[:, :r] * S[:r], Vh[:r]


def psd_sqrt(C, floor=1e-8):
    w, Q = np.linalg.eigh((C + C.T) / 2)
    w = np.maximum(w, floor * max(w.max(), 1e-12))
    return (Q * np.sqrt(w)) @ Q.T, (Q / np.sqrt(w)) @ Q.T


def weighted_lowrank(W, r, Cin=None, wout=None):
    """argmin_{rank r} || Cin^{1/2} (W - AB) diag(wout) ||_F  (closed form)."""
    S, Si = (np.eye(W.shape[0]), np.eye(W.shape[0])) if Cin is None else psd_sqrt(Cin)
    dw = np.ones(W.shape[1]) if wout is None else np.maximum(wout, 1e-8 * wout.max())
    A, B = svd_r(S @ W * dw, r)
    return Si @ A, B / dw


def json_dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True))


def output_aware_lowrank(W, r, Cin, Kout, ridge=1e-3):
    """argmin_{rank r} || Cin^{1/2} (W - AB) Kout ||_F with a small ridge on Kout Kout^T (closed form)."""
    S, Si = psd_sqrt(Cin)
    R = Kout @ Kout.T
    R = R + ridge * np.trace(R) / R.shape[0] * np.eye(R.shape[0])
    P, Pi = psd_sqrt(R)
    A, B = svd_r(S @ W @ P, r)
    return Si @ A, B @ Pi


def distill_local(p_np, l0, A0, B0, c0, n_win=512, steps=1500, bs=4096, lr=3e-3, seed=0, device=None,
                  kl_steps=0, kl_bs=32):
    """Cheaper reference: fit A,B,c so that the target block's MLP output matches the teacher's on real
    training activations (MSE in the residual stream, through GELU/GLU and the frozen W_out), optionally
    followed by kl_steps of end-to-end KL distillation."""
    torch = _torch()
    cc = corpus()
    dev = device or pick_device()
    kind = kind_of(p_np)
    p = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in p_np.items()}
    g = torch.Generator().manual_seed(int(seed) + 4242)
    offs = torch.randint(0, cc["ntr"] - T - 1, (n_win,), generator=g)
    tr = torch.tensor(cc["train"])
    X = tr[offs[:, None] + torch.arange(T)].to(dev)
    with torch.no_grad():
        hs = []
        for i in range(0, n_win, 64):
            xr = t_upto(p, X[i:i + 64], l0)
            hs.append(t_ln(xr, p[f"l{l0}_ln2_g"], p[f"l{l0}_ln2_b"]).reshape(-1, D))
        H = torch.cat(hs)
        Y = torch.cat([t_mlp(p, l0, H[i:i + 8192], kind) for i in range(0, H.shape[0], 8192)])
    A = torch.tensor(A0, dtype=torch.float32, device=dev).requires_grad_()
    B = torch.tensor(B0, dtype=torch.float32, device=dev).requires_grad_()
    c = torch.tensor(c0, dtype=torch.float32, device=dev).requires_grad_()
    opt = torch.optim.Adam([A, B, c], lr=lr)
    N = H.shape[0]
    for it in range(steps):
        idx = torch.randint(0, N, (bs,), generator=g).to(dev)
        lrt = lr * 0.5 * (1 + math.cos(math.pi * it / steps))
        for gp in opt.param_groups:
            gp["lr"] = lrt
        loss = ((t_mlp(p, l0, H[idx], kind, A @ B, c) - Y[idx]) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    A, B, c = (A.detach().cpu().numpy().astype(np.float64), B.detach().cpu().numpy().astype(np.float64),
               c.detach().cpu().numpy().astype(np.float64))
    if kl_steps:
        A, B, c = distill(p_np, l0, A, B, c, steps=kl_steps, bs=kl_bs, lr=lr / 3, seed=seed, device=dev)
    return A, B, c
