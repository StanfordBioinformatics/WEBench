"""Diagonal-memory GRU, fixed r gating (reset tokens detected from memory decays), multi-lambda GN with
subsampled curvature. Role init or generic init."""
from common import *

def sg(x): return 0.5 * np.tanh(0.5 * x) + 0.5

def scan_scalar(A, C):
    out = np.empty_like(C); cur = np.zeros_like(C[:, 0])
    for t in range(C.shape[1]):
        cur = A[:, t] * cur + C[:, t]; out[:, t] = cur
    return out

def forward(P, X, rg, need_jac=False):
    """rg (8,) fixed r-gate per token (1 or 0)."""
    za, un, Wn, Un, w, b = P["za"], P["un"], P["Wn"], P["Un"], P["w"], P["b"]
    M = za.shape[0]; K = Wn.shape[0]
    a = sg(X @ za.T); th = np.tanh(X @ un.T); c = (1 - a) * th
    m = scan_scalar(a, c)
    B, TT, _ = m.shape
    mp = np.concatenate([np.zeros((B, 1, M)), m[:, :-1]], 1)
    r = (X @ rg)[..., None]
    q = mp @ Un.T
    f = np.tanh(X @ Wn.T + r * q)
    y = m @ w[:M] + f @ w[M:M + K] + b
    if not need_jac:
        return y
    wf = w[M:M + K]
    g = wf * (1 - f**2)
    J_Wn = g[..., :, None] * X[..., None, :]
    J_Un = (g * r)[..., :, None] * mp[..., None, :]
    Dza = (a * (1 - a) * (mp - th))[..., None] * X[..., None, :]
    Dun = ((1 - a) * (1 - th**2))[..., None] * X[..., None, :]
    D = np.concatenate([Dza, Dun], -1)
    S = scan_scalar(a[..., None], D)
    Sp = np.concatenate([np.zeros((B, 1, M, 16)), S[:, :-1]], 1)
    dy_dmp = (g * r) @ Un
    J_mem = w[:M, None] * S + dy_dmp[..., None] * Sp
    J_ro = np.concatenate([m, f, np.ones((B, TT, 1))], -1)
    J = np.concatenate([J_mem.reshape(B, TT, -1), J_ro, J_Wn.reshape(B, TT, -1), J_Un.reshape(B, TT, -1)], -1)
    return y, J

def pack(P):
    return np.concatenate([np.concatenate([P["za"], P["un"]], 1).ravel(), P["w"], P["b"], P["Wn"].ravel(), P["Un"].ravel()])

def unpack(v, P):
    M, K = P["za"].shape[0], P["Wn"].shape[0]
    o = 0; Q = {}
    zu = v[o:o + 16 * M].reshape(M, 16); o += 16 * M
    Q["za"], Q["un"] = zu[:, :8].copy(), zu[:, 8:].copy()
    Q["w"] = v[o:o + M + K].copy(); o += M + K
    Q["b"] = v[o:o + 1].copy(); o += 1
    Q["Wn"] = v[o:o + 8 * K].reshape(K, 8).copy(); o += 8 * K
    Q["Un"] = v[o:o + K * M].reshape(K, M).copy(); o += K * M
    return Q

def to_gru(P, rg):
    M, K = P["za"].shape[0], P["Wn"].shape[0]
    Wi = np.zeros((96, 8)); Wh = np.zeros((96, 32)); bi = np.zeros(96); bh = np.zeros(96)
    mi = np.arange(M); fi = np.arange(M, M + K)
    Wi[32 + mi] = P["za"]; Wi[64 + mi] = P["un"]
    Wi[fi] = np.where(rg[None, :] > 0.5, 40.0, -40.0); bi[32 + fi] = -40.0; Wi[64 + fi] = P["Wn"]; Wh[np.ix_(64 + fi, mi)] = P["Un"]
    w = np.zeros(32); w[:M + K] = P["w"]
    return {"weight_ih_l0": Wi, "weight_hh_l0": Wh, "bias_ih_l0": bi, "bias_hh_l0": bh, "out_weight": w[None], "out_bias": P["b"].copy()}

if __name__ == "__main__":
    mod, bank, d, insts = load_all()
    name = sys.argv[1]; M = int(sys.argv[2]); Btr = int(sys.argv[3]); iters = int(sys.argv[4]); init = sys.argv[5]
    nsub = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    inst = insts[name]; src = src_of(mod, inst); freq = src["input_freq"]
    K = 32 - M
    rng = np.random.default_rng(0)
    tok = gen_tok(freq, Btr, 5); Y = lstm_run(src, tok); X = np.eye(8)[tok]
    tok_te = gen_tok(freq, 256, 99); y_te = lstm_run(src, tok_te); X_te = np.eye(8)[tok_te]
    lg = lambda p: np.log(p / (1 - p))
    mode = sys.argv[7] if len(sys.argv) > 7 else "fast"
    if mode == "delay":
        dec = [0.965, 0.993] + [1e-6] * 3 + [0.7, 0.85, 0.5][:max(M - 5, 0)]
    else:
        dec = ([0.965, 0.993, 0.5, 0.8, 0.9, 0.3, 0.7, 0.95, 0.6, 0.97, 0.85, 0.4] * 2)[:M]
    za = np.tile(lg(np.array(dec))[:, None], (1, 8)); un = 0.3 * rng.standard_normal((M, 8))
    if mode == "delay":
        code = np.array([[(x >> b) & 1 for x in range(8)] for b in range(3)]) * 2.0 - 1.0
        un[2:5] = 1.0 * code
    A = np.where(np.abs(freq - 0.12) < 0.005)[0]; Bp = np.where(np.abs(freq - 0.08) < 0.005)[0]; R = int(np.argmin(freq))
    un[0] = 0; un[0, A[0]] = 1.0; un[0, A[1]] = -1.0
    un[1] = 0; un[1, Bp[0]] = 1.0; un[1, Bp[1]] = -1.0
    za[:2, R] = -30.0
    rg = np.ones(8); rg[R] = 0.0
    P = {"za": za, "un": un}
    a = sg(X @ za.T); m = scan_scalar(a, (1 - a) * np.tanh(X @ un.T))
    msd = m.reshape(-1, M).std(0) + 1e-6
    am = sg(za).mean(1); cc = (1 - sg(za)) * np.tanh(un)
    V = rng.standard_normal((K, M)); V /= np.linalg.norm(V, axis=1, keepdims=True)
    U = 1.5 * V / msd; beta = rng.uniform(-1.5, 1.5, K)
    P["Un"] = U * am[None, :]; P["Wn"] = U @ cc + beta[:, None]
    P["w"] = np.zeros(M + K); P["b"] = np.zeros(1)
    y0, J0 = forward(P, X, rg, True)
    nroM = 16 * M
    Hc = J0.reshape(-1, J0.shape[-1])[:, nroM:nroM + M + K + 1]
    sol = np.linalg.lstsq(Hc, Y.ravel(), rcond=None)[0]; P["w"] = sol[:-1]; P["b"] = sol[-1:]
    ev = lambda P: nrmse_pair(forward(P, X_te, rg), y_te)
    print("init test", ev(P), "nparams", pack(P).size, flush=True)
    t0 = time.time(); lam = 1e-2
    for it in range(iters):
        y, J = forward(P, X, rg, True)
        res = (y - Y).ravel(); Jf = J.reshape(len(res), -1); loss = np.mean(res**2)
        if nsub:
            idx = np.arange(0, len(res), max(1, len(res) // nsub))
            G = Jf[idx].T @ Jf[idx] * (len(res) / len(idx))
        else:
            G = Jf.T @ Jf
        g = Jf.T @ res
        dg = np.sqrt(np.diag(G) + 1e-12 * np.diag(G).max())
        Gs = G / dg[:, None] / dg[None, :]
        Us, Ss, _ = np.linalg.svd(Gs)
        gs = Us.T @ (g / dg)
        v = pack(P)
        best = (loss, None, None)
        for lm in [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]:
            step = (Us @ (gs / (Ss + lm))) / dg
            Q = unpack(v - step, P)
            lq = np.mean((forward(Q, X, rg) - Y)**2)
            if lq < best[0]:
                best = (lq, Q, lm)
        if best[1] is not None:
            P = best[1]
        print(it, "train", round(np.sqrt(loss) / Y.std(), 4), "->", round(np.sqrt(best[0]) / Y.std(), 4), "lam", best[2], "test", ev(P), round(time.time() - t0), flush=True)
    print("decays:", np.round(sg(P["za"]), 4))
    G_ = to_gru(P, rg)
    print("GRU check", nrmse_pair(gru_run(G_, tok_te), y_te))

    np.savez(f"dgn2_{name}_M{M}.npz", **{k: v for k, v in P.items()}, rg=rg)
