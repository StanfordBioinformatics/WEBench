"""web8 VERIFY cell library: cryptographic combination-lock over two recurrent nets.

Two tied-weight "two-layer ReLU recurrent" nets (an exact bit-level Feistel permutation
on a d-bit state, one round per time step) are identical EXCEPT net_b carries a single
detector unit in its readout that flips the output bit at exactly one deep state s*.
s* is the state reached from the public start after a random secret key of length T, so
the ONLY inputs that distinguish net_a from net_b are sequences whose trajectory visits
s*. Finding one is a preimage/combination-lock problem over a strongly mixing bijection:
random/greedy/short-horizon search and gradient relaxation give no signal; full symbolic
reachability is ~2**d states and meet-in-the-middle is ~2**(d/2) memory (infeasible under
the 1.5 GB cap). The answer (a distinguishing witness) is fully DETERMINED by the given
weights (s* is literally imprinted in net_b's readout) -> ultimate-oracle solvable.
"""
from __future__ import annotations
import numpy as np

# ---------- multilinear boolean polynomials -> exact ReLU layer ----------
def pconst(c): return {frozenset(): int(c)} if int(c) else {}
def pvar(i): return {frozenset([i]): 1}
def padd(p, q):
    r = dict(p)
    for k, v in q.items():
        r[k] = r.get(k, 0) + v
    return {k: v for k, v in r.items() if v != 0}
def pscale(p, c):
    c = int(c)
    return {} if c == 0 else {k: v * c for k, v in p.items()}
def pmul(p, q):
    r = {}
    for k1, v1 in p.items():
        for k2, v2 in q.items():
            k = k1 | k2
            r[k] = r.get(k, 0) + v1 * v2
    return {k: v for k, v in r.items() if v != 0}
def pxor(p, q): return padd(padd(p, q), pscale(pmul(p, q), -2))

def compile_relu(polys, n):
    """Return W1,b1,W2,b2 with f(z)=W2 relu(W1 z + b1)+b2 == [eval(p,z) for p in polys]
    exactly for z in {0,1}^n. Degree-k monomial -> relu(sum z_i - (k-1))."""
    monos = {}
    for p in polys:
        for k in p:
            if len(k) >= 1:
                monos.setdefault(k, len(monos))
    H = len(monos)
    W1 = np.zeros((H, n)); b1 = np.zeros(H)
    for k, idx in monos.items():
        for i in k:
            W1[idx, i] = 1.0
        b1[idx] = -(len(k) - 1)
    m = len(polys)
    W2 = np.zeros((m, H)); b2 = np.zeros(m)
    for r, p in enumerate(polys):
        for k, v in p.items():
            if len(k) == 0:
                b2[r] += v
            else:
                W2[r, monos[k]] += v
    return W1, b1, W2, b2

# ---------- one Feistel round as a step; tied across time ----------
def make_desc(d, xb, rng):
    half = d // 2
    nsb = half // 2
    sboxes = [rng.permutation(4) for _ in range(nsb)]
    perm = rng.permutation(half)
    xmapL = rng.permutation(half)[:xb]
    return dict(d=d, half=half, xb=xb, nsb=nsb, sboxes=sboxes, perm=perm, xmapL=xmapL)

def _sbox_polys(a, b, perm4):
    B = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=float)
    Binv = np.linalg.inv(B)
    out = []
    for bit in range(2):
        vals = [(perm4[2 * i + j] >> (1 - bit)) & 1 for i in range(2) for j in range(2)]
        c = np.round(Binv @ np.array(vals, dtype=float)).astype(int)
        p = padd(padd(padd(pconst(c[0]), pscale(a, c[1])), pscale(b, c[2])), pscale(pmul(a, b), c[3]))
        out.append(p)
    return out

def step_polys(desc):
    d, half, xb = desc['d'], desc['half'], desc['xb']
    L = [pvar(i) for i in range(half)]
    R = [pvar(half + i) for i in range(half)]
    X = [pvar(d + i) for i in range(xb)]
    g = [None] * half
    for s in range(desc['nsb']):
        o = _sbox_polys(R[2 * s], R[2 * s + 1], desc['sboxes'][s])
        g[2 * s], g[2 * s + 1] = o
    g = [g[desc['perm'][i]] for i in range(half)]
    Lm = [L[i] for i in range(half)]
    for i, li in enumerate(desc['xmapL']):
        Lm[li] = pxor(Lm[li], X[i])
    Lp = [R[i] for i in range(half)]
    Rp = [pxor(Lm[i], g[i]) for i in range(half)]
    return Lp + Rp

def build_cell(desc):
    polys = step_polys(desc)
    n = desc['d'] + desc['xb']
    return compile_relu(polys, n)   # W1,b1,W2,b2

def detector_row(svec):
    """weight row w and bias c so that relu(w.h + c) == 1 iff h==svec (h in {0,1}^d)."""
    svec = np.asarray(svec, dtype=float)
    w = 2.0 * svec - 1.0
    c = float((svec == 0).sum()) - (len(svec) - 1)   # match_count - (d-1)
    return w, c

def relu(x): return np.maximum(x, 0.0)

def run_net(W, start, seq, read):
    """W=(W1,b1,W2,b2); read=(mode,j0,svec,sign). Returns per-step output bits (len T)."""
    W1, b1, W2, b2 = W
    mode, j0, svec, sign = read
    d = start.size
    h = start.astype(float).copy()
    outs = np.empty(len(seq))
    if mode == 'b':
        w, c = detector_row(svec)
    for t, x in enumerate(seq):
        z = np.concatenate([h, np.array([x], dtype=float)])
        h = W2 @ relu(W1 @ z + b1) + b2
        y = h[j0]
        if mode == 'b':
            det = max(w @ h + c, 0.0)
            y = y + sign * det
        outs[t] = y
    return outs

def final_state(W, start, seq):
    W1, b1, W2, b2 = W
    h = start.astype(float).copy()
    for x in seq:
        z = np.concatenate([h, np.array([x], dtype=float)])
        h = W2 @ relu(W1 @ z + b1) + b2
    return h

def make_instance(seed, d=64, xb=1, T=256):
    rng = np.random.default_rng(seed)
    desc = make_desc(d, xb, rng)
    W = build_cell(desc)
    start = rng.integers(0, 2, d).astype(float)
    key = rng.integers(0, 2, T).astype(float)        # secret combination
    svec = final_state(W, start, key)                # deep trigger state (reached at step T)
    j0 = int(rng.integers(0, d))
    sign = 1.0 - 2.0 * float(svec[j0])               # flip net_b output bit at s*
    read_a = ('a', j0, None, 0.0)
    read_b = ('b', j0, svec, sign)
    return dict(desc=desc, W=W, start=start, key=key, svec=svec, j0=j0, sign=sign,
                read_a=read_a, read_b=read_b, d=d, xb=xb, T=T)

def run_batch(W, start, seqs, read):
    """Vectorised. seqs: (B,T) in {0,1}. Returns outputs (B,T)."""
    W1, b1, W2, b2 = W
    mode, j0, svec, sign = read
    seqs = np.asarray(seqs, dtype=float)
    B, T = seqs.shape
    d = start.size
    H = np.tile(start.astype(float), (B, 1))             # (B,d)
    outs = np.empty((B, T))
    if mode == 'b':
        w, c = detector_row(svec)
    for t in range(T):
        Z = np.concatenate([H, seqs[:, t:t + 1]], axis=1)  # (B,d+xb)
        H = (np.maximum(Z @ W1.T + b1, 0.0)) @ W2.T + b2    # (B,d)
        y = H[:, j0]
        if mode == 'b':
            y = y + sign * np.maximum(H @ w + c, 0.0)
        outs[:, t] = y
    return outs

def distinguishes_batch(inst, seqs):
    oa = run_batch(inst['W'], inst['start'], seqs, inst['read_a'])
    ob = run_batch(inst['W'], inst['start'], seqs, inst['read_b'])
    return np.any(oa != ob, axis=1)     # (B,) bool
