"""web8 READ library: long-horizon survival probability of an exact ReLU recurrent automaton.

Hidden automaton (private draw per instance): bounded counter c in [0..W] moved by a token/phase delta table
D[sigma, phase] in {-2..2}; leaving [0..W] kills the run (absorbing). A code-progress register k in [0..L-1]
tracks a secret length-L token code; completing the code sets a permanent shield bit s that turns the lower wall into
a reflecting wall. Phase alternates 0/1 each step. The automaton is compiled into an exact 3-layer ReLU step map
h' = W3 relu(W2 relu(W1 [h; x] + b1) + b2) on a 6-dim integer state, then obfuscated (random mixing of the state,
hidden-unit permutation and positive rescaling). Read target: log10 P(alive at T) under i.i.d. uniform tokens.
"""
from __future__ import annotations

import numpy as np

S = 8          # alphabet
L = 6          # code length
T = 256
NMAX = 160     # stated bound on reachable alive states
IDX = dict(c=0, k=1, s=2, a=3, p0=4, p1=5)
DH = 6


# ------------------------------------------------------------------ automaton
def draw_law(rng):
    while True:
        W = int(rng.integers(6, 10))
        D = rng.choice(np.array([-2, -1, 0, 1, 2]), size=(S, 2), p=[0.2, 0.25, 0.1, 0.25, 0.2])
        if np.abs(D.sum()) > 4:
            continue
        if len(set(D[:, 0].tolist())) < 3 or len(set(D[:, 1].tolist())) < 3:
            continue
        K = rng.integers(0, S, size=L)
        if len(set(K.tolist())) < 4:
            continue
        c0 = int(rng.integers(2, W - 1))
        return dict(W=W, D=D.astype(int), K=K.astype(int), c0=c0)


def dfa_step(law, st, sig, shield_on=True):
    c, k, s, ph = st
    W, D, K = law["W"], law["D"], law["K"]
    c2 = c + int(D[sig, ph])
    if c2 < 0:
        if s == 1 and shield_on:
            c2 = 0
        else:
            return None
    if c2 > W:
        return None
    if s == 0:
        if sig == K[k]:
            k2 = k + 1
        else:
            k2 = 1 if sig == K[0] else 0
        s2 = 0
        if k2 == L:
            k2, s2 = 0, 1
    else:
        k2, s2 = 0, 1
    return (c2, k2, s2, 1 - ph)


def dfa_reach(law, shield_on=True):
    start = (law["c0"], 0, 0, 0)
    idx = {start: 0}
    order = [start]
    nxt = []
    i = 0
    while i < len(order):
        row = []
        for sig in range(S):
            t = dfa_step(law, order[i], sig, shield_on)
            if t is not None and t not in idx:
                idx[t] = len(order)
                order.append(t)
            row.append(-1 if t is None else idx[t])
        nxt.append(row)
        i += 1
    return order, np.array(nxt, dtype=int)


def survival_curve(nxt, T=T):
    n = nxt.shape[0]
    P = np.zeros((n, n))
    for i in range(n):
        for j in nxt[i]:
            if j >= 0:
                P[i, j] += 1.0 / S
    v = np.zeros(n)
    v[0] = 1.0
    out = np.zeros(T + 1)
    out[0] = 1.0
    for t in range(1, T + 1):
        v = v @ P
        out[t] = v.sum()
    return out


def truth_log10(law):
    _, nxt = dfa_reach(law)
    return float(np.log10(survival_curve(nxt)[T]))


# ------------------------------------------------------------------ exact ReLU compilation
def compile_net(law):
    W, D, K = law["W"], law["D"], law["K"]
    # layer 1 units on true state z (6) and x (8)
    l1 = []  # (wz(6), wx(8), b)

    def unit(wz=None, wx=None, b=0.0):
        a = np.zeros(DH) if wz is None else np.asarray(wz, float)
        bx = np.zeros(S) if wx is None else np.asarray(wx, float)
        l1.append((a, bx, float(b)))
        return len(l1) - 1

    rc = {v: unit(np.eye(DH)[IDX["c"]], None, -v) for v in range(-1, W + 2)}
    rk = {u: unit(np.eye(DH)[IDX["k"]], None, -u) for u in range(-1, L + 1)}
    us = unit(np.eye(DH)[IDX["s"]])
    ua = unit(np.eye(DH)[IDX["a"]])
    up = [unit(np.eye(DH)[IDX["p0"]]), unit(np.eye(DH)[IDX["p1"]])]
    ux = [unit(None, np.eye(S)[j]) for j in range(S)]
    H1 = len(l1)

    def ind_c(v):
        w = np.zeros(H1)
        w[rc[v - 1]] += 1; w[rc[v]] -= 2; w[rc[v + 1]] += 1
        return w, 0.0

    def ind_k(u):
        w = np.zeros(H1)
        w[rk[u - 1]] += 1; w[rk[u]] -= 2; w[rk[u + 1]] += 1
        return w, 0.0

    def ind_id(i):
        w = np.zeros(H1); w[i] = 1.0
        return w, 0.0

    def ind_not(i):
        w = np.zeros(H1); w[i] = -1.0
        return w, 1.0

    ands = []  # (w over l1, bias, out(6))

    def AND(inds, out):
        w = sum(x[0] for x in inds)
        b = sum(x[1] for x in inds) - (len(inds) - 1)
        ands.append((w, b, np.asarray(out, float)))

    for v in range(W + 1):
        for sig in range(S):
            for ph in range(2):
                c2 = v + int(D[sig, ph])
                out = np.zeros(DH)
                out[IDX["a"]] = 1.0
                out[IDX["p1"] if ph == 0 else IDX["p0"]] = 1.0
                base = [ind_id(ua), ind_c(v), ind_id(ux[sig]), ind_id(up[ph])]
                if 0 <= c2 <= W:
                    out[IDX["c"]] = c2
                    AND(base, out)
                elif c2 < 0:
                    AND(base + [ind_id(us)], out)
    for u in range(L):
        for sig in range(S):
            k2 = (u + 1) if sig == K[u] else (1 if sig == K[0] else 0)
            out = np.zeros(DH)
            if k2 == L:
                out[IDX["s"]] = 1.0
            else:
                out[IDX["k"]] = k2
            AND([ind_id(ua), ind_k(u), ind_id(ux[sig]), ind_not(us)], out)
    out = np.zeros(DH); out[IDX["s"]] = 1.0
    AND([ind_id(ua), ind_id(us)], out)

    W1z = np.stack([x[0] for x in l1]); W1x = np.stack([x[1] for x in l1]); b1 = np.array([x[2] for x in l1])
    A = np.stack([x[0] for x in ands]); ab = np.array([x[1] for x in ands]); O = np.stack([x[2] for x in ands], 1)
    # saturating AND: relu(4 pre - 2) - relu(4 pre - 3)
    W2 = np.concatenate([4 * A, 4 * A]); b2 = np.concatenate([4 * ab - 2, 4 * ab - 3])
    W3 = np.concatenate([O, -O], 1)
    return dict(W1z=W1z, W1x=W1x, b1=b1, W2=W2, b2=b2, W3=W3)


def true_state(st):
    z = np.zeros(DH)
    if st is None:
        return z
    c, k, s, ph = st
    z[IDX["c"]] = c; z[IDX["k"]] = k; z[IDX["s"]] = s; z[IDX["a"]] = 1.0
    z[IDX["p0" if ph == 0 else "p1"]] = 1.0
    return z


def obfuscate(net, law, rng):
    while True:
        M = rng.normal(size=(DH, DH))
        if np.linalg.cond(M) < 15:
            break
    Mi = np.linalg.inv(M)
    p1 = rng.permutation(net["W1z"].shape[0]); a1 = np.exp(rng.uniform(-0.7, 0.7, size=p1.size))
    p2 = rng.permutation(net["W2"].shape[0]); a2 = np.exp(rng.uniform(-0.7, 0.7, size=p2.size))
    W1 = np.concatenate([net["W1z"] @ Mi, net["W1x"]], 1)[p1] * a1[:, None]
    b1 = net["b1"][p1] * a1
    W2 = (net["W2"][:, p1] / a1[None, :])[p2] * a2[:, None]
    b2 = net["b2"][p2] * a2
    W3 = M @ (net["W3"][:, p2] / a2[None, :])
    h0 = M @ true_state((law["c0"], 0, 0, 0))
    r = Mi[IDX["a"]].copy()     # y = r . h
    return dict(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, h0=h0, r=r), M


# ------------------------------------------------------------------ running the visible network
def step(P, H, X):
    """H (B,6) mixed states, X (B,) int tokens -> next (B,6)."""
    Xo = np.eye(S)[X]
    z1 = np.maximum(np.concatenate([H, Xo], 1) @ P["W1"].T + P["b1"], 0)
    z2 = np.maximum(z1 @ P["W2"].T + P["b2"], 0)
    return z2 @ P["W3"].T


def step_all(P, H):
    """Apply every token to every state: H (N,6) -> (S,N,6)."""
    N = H.shape[0]
    Hs = np.repeat(H[None], S, 0).reshape(-1, DH)
    Xs = np.repeat(np.arange(S), N)
    return step(P, Hs, Xs).reshape(S, N, DH)


def run_outputs(P, seqs):
    seqs = np.asarray(seqs, dtype=int)
    B, TT = seqs.shape
    H = np.repeat(P["h0"][None], B, 0)
    ys = np.zeros((B, TT))
    for t in range(TT):
        H = step(P, H, seqs[:, t])
        ys[:, t] = H @ P["r"]
    return ys


def verify(P, law, M):
    """Exact check that the visible network implements the automaton on every reachable state and token."""
    order, nxt = dfa_reach(law)
    Z = np.stack([true_state(st) for st in order])
    Hm = Z @ M.T
    Nx = step_all(P, Hm)
    err = 0.0
    for sg in range(S):
        for i in range(len(order)):
            j = nxt[i, sg]
            if j >= 0:
                err = max(err, float(np.abs(Nx[sg, i] - Hm[j]).max()))
            else:
                err = max(err, abs(float(Nx[sg, i] @ P["r"])))
                z2 = step_all(P, Nx[sg, i][None])
                err = max(err, float(np.abs(z2).max()))
    return err


# ------------------------------------------------------------------ weights-only exact reader (reference)
def bfs_read(P, rounds=48, nmax=NMAX, tol=1e-6):
    """Reference reader using ONLY the visible weights: BFS closure of the reachable state set by repeated one-step
    expansion with every token (fixed shapes; dedupe by distance), then exact transfer-matrix propagation of the
    uniform-token measure for T steps. Returns (log10 survival, n_states)."""
    H = P["h0"][None].copy()
    for _ in range(rounds):
        Nx = step_all(P, H).reshape(-1, DH)
        allh = np.concatenate([H, Nx])
        keep = []
        for i in range(allh.shape[0]):
            if not keep:
                keep.append(i); continue
            d = np.abs(allh[keep] - allh[i]).max(1)
            if d.min() > tol:
                keep.append(i)
        newH = allh[keep]
        if newH.shape[0] == H.shape[0]:
            H = newH
            break
        H = newH
        if H.shape[0] > nmax:
            break
    N = H.shape[0]
    Nx = step_all(P, H)                      # (S,N,6)
    alive = H @ P["r"] > 0.5
    Pm = np.zeros((N, N))
    for sg in range(S):
        d = np.abs(Nx[sg][:, None, :] - H[None, :, :]).max(2)
        Pm += (d < tol).astype(float) / S
    Pm = Pm * alive[:, None] * alive[None, :]
    v = np.zeros(N); v[0] = 1.0   # H[0] is h0
    for _ in range(T):
        v = v @ Pm
    return float(np.log10(max(v.sum(), 1e-300))), N


def sample_read(P, nseq, tsteps, closure, rng, T_eval=T, tol=1e-6):
    """Baseline: discover states from random sequences, then `closure` rounds of one-step expansion; transitions to
    undiscovered states are treated as death; exact propagation on the discovered chain."""
    seqs = rng.integers(0, S, size=(nseq, tsteps))
    H = np.repeat(P["h0"][None], nseq, 0)
    pts = [P["h0"][None]]
    for t in range(tsteps):
        H = step(P, H, seqs[:, t])
        al = H @ P["r"] > 0.5
        pts.append(H[al])
    allp = np.concatenate(pts)
    key = np.round(allp, 5)
    _, ui = np.unique(key, axis=0, return_index=True)
    ui = np.sort(ui)
    St = allp[ui]
    for _ in range(closure):
        Nx = step_all(P, St).reshape(-1, DH)
        al = Nx @ P["r"] > 0.5
        allp = np.concatenate([St, Nx[al]])
        _, ui = np.unique(np.round(allp, 5), axis=0, return_index=True)
        St = allp[np.sort(ui)]
    N = St.shape[0]
    Nx = step_all(P, St)
    Pm = np.zeros((N, N))
    for sg in range(S):
        d = np.abs(Nx[sg][:, None, :] - St[None, :, :]).max(2)
        Pm += (d < tol).astype(float) / S
    v = np.zeros(N); v[0] = 1.0
    for _ in range(T_eval):
        v = v @ Pm
    return float(np.log10(max(v.sum(), 1e-300))), N


def dfa_mc(law, nseq, tsteps, rng):
    """Monte-Carlo survival curve (exactly equivalent to running the network) up to tsteps."""
    order, nxt = dfa_reach(law)
    st = np.zeros(nseq, dtype=int)
    alive = np.ones(nseq, bool)
    curve = np.zeros(tsteps + 1); curve[0] = 1.0
    for t in range(1, tsteps + 1):
        sig = rng.integers(0, S, size=nseq)
        nx = nxt[st, sig]
        alive &= nx >= 0
        st = np.where(alive, nx, 0)
        curve[t] = alive.mean()
    return curve


def bfs_table(P, tol=1e-6):
    """Reachable states (via bfs closure) and the exact next-state index table (-1 = dead) of the visible network;
    used as an exact fast simulator of the network for sampling baselines."""
    H = P["h0"][None].copy()
    for _ in range(64):
        Nx = step_all(P, H).reshape(-1, DH)
        allh = np.concatenate([H, Nx[Nx @ P["r"] > 0.5]])
        _, ui = np.unique(np.round(allh, 5), axis=0, return_index=True)
        newH = allh[np.sort(ui)]
        if newH.shape[0] == H.shape[0]:
            break
        H = newH
    Nx = step_all(P, H)
    nxt = -np.ones((H.shape[0], S), dtype=int)
    for sg in range(S):
        d = np.abs(Nx[sg][:, None, :] - H[None, :, :]).max(2)
        ok = d.min(1) < tol
        nxt[ok, sg] = d.argmin(1)[ok]
    return H, nxt


def smc_table(nxt, N, rng, T=T):
    """Sequential Monte Carlo with resampling (go-with-the-winners) on the exact simulator."""
    st = np.zeros(N, int)
    lw = 0.0
    for _ in range(T):
        nx = nxt[st, rng.integers(0, S, N)]
        al = nx >= 0
        f = al.mean()
        if f == 0:
            return -300.0
        lw += np.log10(f)
        sv = nx[al]
        st = sv[rng.integers(0, sv.size, N)]
    return float(lw)
