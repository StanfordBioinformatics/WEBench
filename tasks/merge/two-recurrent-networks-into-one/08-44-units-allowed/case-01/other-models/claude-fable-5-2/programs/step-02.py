# WHY: Weight-only block analysis: split units into gated (N) and constant-gate/linear (L) sets, look at block norms/singular values, and build the effective linear subsystem (M, inputs, outputs) to check its controllable/observable order.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
S = np.load("/work/src.npz")
H = 64
def sig(u): return 0.5 * (1 + np.tanh(u / 2))
for P in "AB":
    Wih = S[P + "_W_ih"]; Whh = S[P + "_W_hh"]; bih = S[P + "_b_ih"]; bhh = S[P + "_b_hh"]; V = S[P + "_V"]; c = S[P + "_c"]
    Wir, Wiz, Win = Wih[:H], Wih[H:2*H], Wih[2*H:]
    Whr, Whz, Whn = Whh[:H], Whh[H:2*H], Whh[2*H:]
    bir, biz, bin_ = bih[:H], bih[H:2*H], bih[2*H:]
    bhr, bhz, bhn = bhh[:H], bhh[H:2*H], bhh[2*H:]
    N = np.where(np.abs(Whr).sum(1) > 0)[0]; L = np.where(np.abs(Whr).sum(1) == 0)[0]
    print("=====", P, "N:", N, "nL:", len(L))
    zL = sig(biz[L] + bhz[L]); rL = sig(bir[L] + bhr[L])
    print("zL sorted:", np.round(np.sort(zL), 3))
    print("rL sorted:", np.round(np.sort(rL), 3))
    def nrm(M): return np.linalg.norm(M)
    blocks = {"Whr[N,N]": Whr[np.ix_(N, N)], "Whr[N,L]": Whr[np.ix_(N, L)], "Whz[N,N]": Whz[np.ix_(N, N)], "Whz[N,L]": Whz[np.ix_(N, L)],
              "Whn[N,N]": Whn[np.ix_(N, N)], "Whn[N,L]": Whn[np.ix_(N, L)], "Whn[L,N]": Whn[np.ix_(L, N)], "Whn[L,L]": Whn[np.ix_(L, L)],
              "V[:,N]": V[:, N], "V[:,L]": V[:, L], "Win[N]": Win[N], "Win[L]": Win[L], "Wir[N]": Wir[N], "Wiz[N]": Wiz[N]}
    for k, M in blocks.items():
        s = np.linalg.svd(M, compute_uv=False)
        print(k, M.shape, "fro=%.4g absmax=%.4g" % (nrm(M), np.abs(M).max()), "sv:", np.round(s, 4))
    # stacked reads of L by N-units' gates and outputs
    C = np.vstack([Whr[np.ix_(N, L)], Whz[np.ix_(N, L)], Whn[np.ix_(N, L)], V[:, L]])
    print("C (all reads of L from N gates + V) sv:", np.round(np.linalg.svd(C, compute_uv=False), 4))
    Call = np.vstack([Whr[np.ix_(N, L)], Whz[np.ix_(N, L)], Whn[np.ix_(N, L)], V[:, L], Whn[np.ix_(L, L)]])
    print("C incl L->L sv:", np.round(np.linalg.svd(Call, compute_uv=False), 4))
    # effective linear system for L in linear regime
    D = np.diag(zL); R = np.diag(rL); I = np.eye(len(L))
    M = D + (I - D) @ R @ Whn[np.ix_(L, L)]
    Bh = (I - D) @ R @ Whn[np.ix_(L, N)]
    Bx = (I - D) @ Win[L]
    b0 = (I - D) @ (bin_[L] + rL * bhn[L])
    ev = np.linalg.eigvals(M)
    print("eig(M) abs sorted:", np.round(np.sort(np.abs(ev))[::-1], 4))
    print("eig(M):", np.round(ev[np.argsort(-np.abs(ev))], 4))
    print("Bh sv:", np.round(np.linalg.svd(Bh, compute_uv=False), 5))
    print("Bx sv:", np.round(np.linalg.svd(Bx, compute_uv=False), 5))
    print("[Bh Bx] sv:", np.round(np.linalg.svd(np.hstack([Bh, Bx]), compute_uv=False), 5))
    print("b0 norm:", nrm(b0), "max", np.abs(b0).max())
    B = np.hstack([Bh, Bx])
    # controllability / observability matrices
    Ctrl = [B]; Obs = [C]
    for i in range(47):
        Ctrl.append(M @ Ctrl[-1]); Obs.append(Obs[-1] @ M)
    Ctrl = np.hstack(Ctrl); Obs = np.vstack(Obs)
    print("ctrl sv:", np.linalg.svd(Ctrl, compute_uv=False)[:48])
    print("obs sv:", np.linalg.svd(Obs, compute_uv=False)[:48])
