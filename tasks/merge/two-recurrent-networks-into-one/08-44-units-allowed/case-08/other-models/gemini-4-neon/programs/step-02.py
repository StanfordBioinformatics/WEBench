# WHY: Inspect the 2x2 block structure between the constant-gate (L) and dynamic-gate (N) unit groups in both A and B to understand their exact dynamics and coupling.
import numpy as np

def inspect_blocks(prefix):
    print(f"\n================ BLOCK ANALYSIS: {prefix} ================")
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    H = W_hh.shape[1]

    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]

    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    print(f"|L| = {len(L)}, |N| = {len(N)}")
    print(f"L indices: {L.tolist()}")
    print(f"N indices: {N.tolist()}")

    # Check exact zeros and norms of each block
    for name, M in [('W_ir', W_ir), ('W_iz', W_iz), ('W_in', W_in)]:
        print(f"  {name}: L fro={np.linalg.norm(M[L]):.6e} max={np.abs(M[L]).max():.6e} | "
              f"N fro={np.linalg.norm(M[N]):.6e} max={np.abs(M[N]).max():.6e}")

    for name, M in [('W_hr', W_hr), ('W_hz', W_hz), ('W_hn', W_hn)]:
        for rname, ridx in [('L', L), ('N', N)]:
            for cname, cidx in [('L', L), ('N', N)]:
                blk = M[np.ix_(ridx, cidx)]
                print(f"  {name}[{rname},{cname}] shape={blk.shape}: fro={np.linalg.norm(blk):.6e}, max={np.abs(blk).max():.6e}, "
                      f"min_nz={np.abs(blk[blk!=0]).min() if np.any(blk!=0) else 0:.6e}")

    # Check V on L and N
    print(f"  V[:, L] fro={np.linalg.norm(V[:, L]):.6e} max={np.abs(V[:, L]).max():.6e}")
    print(f"  V[:, N] fro={np.linalg.norm(V[:, N]):.6e} max={np.abs(V[:, N]).max():.6e}")

    # Check biases of L
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    eff_b_n_L = b_in[L] + r_L * b_hn[L]
    print(f"  L: r_L in [{r_L.min():.4f}, {r_L.max():.4f}], z_L in [{z_L.min():.4f}, {z_L.max():.4f}]")
    print(f"  L: max |b_in|={np.abs(b_in[L]).max():.6e}, max |b_hn|={np.abs(b_hn[L]).max():.6e}, "
          f"max |b_in + r_L*b_hn|={np.abs(eff_b_n_L).max():.6e}")

    # Effective linear operator on L if tanh(u) ~ u!
    # n_L = tanh(W_in[L] x + r_L * (W_hn[L,L] h_L + W_hn[L,N] h_N) + eff_b_n_L)
    # h_L(t) = z_L * h_L(t-1) + (1 - z_L) * n_L(t)
    # If linear: h_L(t) = A_LL h_L(t-1) + A_LN h_N(t-1) + B_Lx x_t + d_L
    A_LL = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    A_LN = np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, N)]
    B_Lx = np.diag(1 - z_L) @ W_in[L]

    print(f"  Linearized A_LL: fro={np.linalg.norm(A_LL):.4f}, sv[:10]={np.round(np.linalg.svd(A_LL, compute_uv=False)[:10], 4)}")
    eigvals = np.linalg.eigvals(A_LL)
    eigvals_sorted = eigvals[np.argsort(-np.abs(eigvals))]
    print(f"  A_LL top-20 |eigvals|: {np.round(np.abs(eigvals_sorted[:20]), 5)}")
    print(f"  A_LL eigvals[:12]: {np.round(eigvals_sorted[:12], 4)}")
    print(f"  A_LL |eigvals| rest: {np.round(np.abs(eigvals_sorted[20:]), 5)}")

    print(f"  B_Lx fro={np.linalg.norm(B_Lx):.6e}, sv={np.round(np.linalg.svd(B_Lx, compute_uv=False), 6)}")
    print(f"  A_LN fro={np.linalg.norm(A_LN):.6e}, sv={np.round(np.linalg.svd(A_LN, compute_uv=False), 6)}")

    # Check rank of W_hn[L, L], W_hn[L, N], W_in[L], and all readout matrices from L:
    # Readouts from L are V[:, L], W_hr[N, L], W_hz[N, L], W_hn[N, L]
    C_L = np.vstack([V[:, L], W_hr[np.ix_(N, L)], W_hz[np.ix_(N, L)], W_hn[np.ix_(N, L)]])
    sv_CL = np.linalg.svd(C_L, compute_uv=False)
    print(f"  Readout C_L shape={C_L.shape}, top-20 sv: {np.round(sv_CL[:20], 4)}")
    print(f"  Readout C_L sv[20:]: {np.round(sv_CL[20:], 4)}")

    # Check controllability / observability rank of (A_LL, [B_Lx, A_LN], C_L)
    # Wait: first check norms of W_hn[L, N] and W_in[L]
    print(f"  W_hn[L, L] sv[:20]: {np.round(np.linalg.svd(W_hn[np.ix_(L, L)], compute_uv=False)[:20], 4)}")
    print(f"  W_hn[L, L] sv[20:]: {np.round(np.linalg.svd(W_hn[np.ix_(L, L)], compute_uv=False)[20:], 4)}")

inspect_blocks('A')
inspect_blocks('B')
