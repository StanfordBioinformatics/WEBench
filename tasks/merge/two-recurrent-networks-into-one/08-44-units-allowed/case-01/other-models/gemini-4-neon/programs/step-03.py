# WHY: Inspect the exact block structure (16 gated units S vs 48 constant-gate units L) of A and B, including zero patterns, ranks, spectra, effective linear dynamics of L, and A-vs-B comparisons.
import numpy as np

def split_gru(prefix):
    W_ih = W[prefix + "_W_ih"]
    W_hh = W[prefix + "_W_hh"]
    b_ih = W[prefix + "_b_ih"]
    b_hh = W[prefix + "_b_hh"]
    V = W[prefix + "_V"]
    c = W[prefix + "_c"]
    H = 64
    d = {
        "W_ih": W_ih, "W_hh": W_hh, "b_ih": b_ih, "b_hh": b_hh, "V": V, "c": c,
        "W_ir": W_ih[0:H], "W_iz": W_ih[H:2*H], "W_in": W_ih[2*H:3*H],
        "W_hr": W_hh[0:H], "W_hz": W_hh[H:2*H], "W_hn": W_hh[2*H:3*H],
        "b_ir": b_ih[0:H], "b_iz": b_ih[H:2*H], "b_in": b_ih[2*H:3*H],
        "b_hr": b_hh[0:H], "b_hz": b_hh[H:2*H], "b_hn": b_hh[2*H:3*H],
    }
    S = np.where(np.linalg.norm(d["W_hr"], axis=1) > 0)[0]
    L = np.where(np.linalg.norm(d["W_hr"], axis=1) == 0)[0]
    d["S"] = S
    d["L"] = L
    return d

A = split_gru("A")
B = split_gru("B")

def sig(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

for name, M in [("A", A), ("B", B)]:
    S, L = M["S"], M["L"]
    print(f"\n================ {name}: |S|={len(S)}, |L|={len(L)} ================")
    print("S indices:", S.tolist())
    print("L indices:", L.tolist())
    for g in ["r", "z", "n"]:
        Wih_g = M["W_i" + g]
        Whh_g = M["W_h" + g]
        print(f"  Gate {g}:")
        for rname, ridx in [("S", S), ("L", L)]:
            blk_i = Wih_g[ridx]
            print(f"    W_i{g}[{rname}]    shape={str(blk_i.shape):8s} fro={np.linalg.norm(blk_i):9.4f} max={np.abs(blk_i).max():9.5f} zeros={(blk_i==0).sum()}/{blk_i.size}")
            for cname, cidx in [("S", S), ("L", L)]:
                blk_h = Whh_g[np.ix_(ridx, cidx)]
                svals = np.linalg.svd(blk_h, compute_uv=False)
                r1e3 = (svals > 1e-3).sum()
                r1e6 = (svals > 1e-6).sum()
                print(f"    W_h{g}[{rname},{cname}] shape={str(blk_h.shape):8s} fro={np.linalg.norm(blk_h):9.4f} max={np.abs(blk_h).max():9.5f} "
                      f"zeros={(blk_h==0).sum():4d}/{blk_h.size:<4d} rk(>1e-6)={r1e6:2d} rk(>1e-3)={r1e3:2d}")
    print(f"  V[:, S] fro={np.linalg.norm(M['V'][:, S]):.4f} max={np.abs(M['V'][:, S]).max():.5f}")
    print(f"  V[:, L] fro={np.linalg.norm(M['V'][:, L]):.4f} max={np.abs(M['V'][:, L]).max():.5f}")

    # Analyze constant-gate L units
    rL = sig(M["b_ir"][L] + M["b_hr"][L])
    zL = sig(M["b_iz"][L] + M["b_hz"][L])
    eff_bL = M["b_in"][L] + rL * M["b_hn"][L]
    print(f"  L constant r range: [{rL.min():.4f}, {rL.max():.4f}]")
    print(f"  L constant z range: [{zL.min():.4f}, {zL.max():.4f}]")
    print(f"  L effective bias (b_in + r*b_hn): max_abs={np.abs(eff_bL).max():.3e}, norm={np.linalg.norm(eff_bL):.3e}")
    print(f"  L W_in[L] max_abs={np.abs(M['W_in'][L]).max():.3e}, fro={np.linalg.norm(M['W_in'][L]):.3e}")

    # Effective linearized state transition matrix for L:
    # h_L(t) = diag(zL) h_L(t-1) + diag(1-zL) * diag(rL) * W_hn[L,L] h_L(t-1) + diag(1-zL) * W_in[L] x_t + ...
    A_LL = np.diag(zL) + np.diag((1.0 - zL) * rL) @ M["W_hn"][np.ix_(L, L)]
    B_Lx = np.diag(1.0 - zL) @ M["W_in"][L]
    B_LS = np.diag((1.0 - zL) * rL) @ M["W_hn"][np.ix_(L, S)]
    # Readouts from L: V[:, L] and W_hr[S, L], W_hz[S, L], W_hn[S, L]
    C_L = np.vstack([M["V"][:, L], M["W_hr"][np.ix_(S, L)], M["W_hz"][np.ix_(S, L)], M["W_hn"][np.ix_(S, L)]])
    print(f"  B_Lx fro={np.linalg.norm(B_Lx):.4e}, B_LS fro={np.linalg.norm(B_LS):.4e}")
    print(f"  A_LL svd top15:", np.round(np.linalg.svd(A_LL, compute_uv=False)[:15], 4))
    eigs = np.linalg.eigvals(A_LL)
    eigs_sorted = eigs[np.argsort(-np.abs(eigs))]
    print(f"  A_LL eigs (top 20 by |lam|):", ", ".join(f"{e.real:+.4f}{e.imag:+.4f}j(|{abs(e):.4f}|)" for e in eigs_sorted[:20]))
    print(f"  A_LL eigs (20..48 |lam|):", np.round(np.abs(eigs_sorted[20:]), 4))
    print(f"  C_L shape={C_L.shape}, svd top20:", np.round(np.linalg.svd(C_L, compute_uv=False)[:20], 4))
    print(f"  C_L svd 20..48:", np.round(np.linalg.svd(C_L, compute_uv=False)[20:], 4))
    print(f"  W_hn[L,L] svd top20:", np.round(np.linalg.svd(M["W_hn"][np.ix_(L, L)], compute_uv=False)[:20], 4))
    print(f"  W_hn[L,L] svd 20..48:", np.round(np.linalg.svd(M["W_hn"][np.ix_(L, L)], compute_uv=False)[20:], 4))
    print(f"  B_LS svd:", np.round(np.linalg.svd(B_LS, compute_uv=False), 5))
    print(f"  B_Lx svd:", np.round(np.linalg.svd(B_Lx, compute_uv=False), 5))

# Also check S_A vs S_B similarities!
print("\n================ S_A vs S_B COMPARISON ================")
SA, SB = A["S"], B["S"]
def s_feat(M, sign_n=1):
    S = M["S"]
    return np.hstack([
        M["W_ir"][S], (M["b_ir"][S] + M["b_hr"][S])[:, None],
        M["W_iz"][S], (M["b_iz"][S] + M["b_hz"][S])[:, None],
        sign_n * M["W_in"][S], (sign_n * M["b_in"][S])[:, None],
        (sign_n * M["b_hn"][S])[:, None],
    ])
FA = s_feat(A, +1)
FBp = s_feat(B, +1)
FBm = s_feat(B, -1)
nr = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
Sp = nr(FA) @ nr(FBp).T
Sm = nr(FA) @ nr(FBm).T
Sbest = np.maximum(Sp, Sm)
for i in range(16):
    j = Sbest[i].argmax()
    sgn = "+" if Sp[i, j] >= Sm[i, j] else "-"
    diff = np.linalg.norm(FA[i] - (FBp[j] if sgn == "+" else FBm[j]))
    print(f"  A_S[{i:2d}] (u{SA[i]:2d}) <-> {sgn}B_S[{j:2d}] (u{SB[j]:2d})  cos={Sbest[i,j]:.5f}  L2_diff={diff:.5f}")
