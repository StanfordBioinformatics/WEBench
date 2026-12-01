# WHY: Inspect shapes, norms, sparsity, bias ranges, SVD spectra, and per-unit statistics of source GRUs A and B to understand their structure.
import numpy as np

print("type(W):", type(W))
if isinstance(W, dict):
    keys = sorted(W.keys())
else:
    keys = sorted(W.files) if hasattr(W, 'files') else dir(W)
print("keys:", keys)

for prefix in ['A', 'B']:
    print(f"\n================ SOURCE {prefix} ================")
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
        print(f"{name:5s} shape={str(arr.shape):10s} min={arr.min():+.4f} max={arr.max():+.4f} "
              f"std={arr.std():.4f} fro={np.linalg.norm(arr):.4f} "
              f"near0(<1e-3)={(np.abs(arr)<1e-3).mean():.3f} exact0={(arr==0).mean():.3f}")

    # Split into r, z, n gates
    gates = {'r': slice(0, H), 'z': slice(H, 2*H), 'n': slice(2*H, 3*H)}
    for g, sl in gates.items():
        wih = W_ih[sl]
        whh = W_hh[sl]
        b_tot = b_ih[sl] + b_hh[sl]
        sv_ih = np.linalg.svd(wih, compute_uv=False)
        sv_hh = np.linalg.svd(whh, compute_uv=False)
        print(f"  Gate {g}: W_ih_fro={np.linalg.norm(wih):.3f}, W_hh_fro={np.linalg.norm(whh):.3f}, "
              f"b_ih=[{b_ih[sl].min():+.2f},{b_ih[sl].max():+.2f}], b_hh=[{b_hh[sl].min():+.2f},{b_hh[sl].max():+.2f}], "
              f"b_tot=[{b_tot.min():+.2f},{b_tot.max():+.2f}]")
        print(f"    W_hh top-20 sv: {np.round(sv_hh[:20], 3)}")
        print(f"    W_hh sv 20..40: {np.round(sv_hh[20:40], 3)}")
        print(f"    W_hh sv 40..64: {np.round(sv_hh[40:], 3)}")
        print(f"    W_ih sv:        {np.round(sv_ih, 3)}")

    sv_V = np.linalg.svd(V, compute_uv=False)
    print(f"  V sv: {np.round(sv_V, 4)}, c: {np.round(c, 4)}")

    # Per-unit norms: incoming (rows of r, z, n) and outgoing (cols of W_hh and cols of V)
    in_r = np.linalg.norm(np.hstack([W_ih[0:H], W_hh[0:H]]), axis=1)
    in_z = np.linalg.norm(np.hstack([W_ih[H:2*H], W_hh[H:2*H]]), axis=1)
    in_n = np.linalg.norm(np.hstack([W_ih[2*H:3*H], W_hh[2*H:3*H]]), axis=1)
    out_hh = np.linalg.norm(W_hh, axis=0)
    out_V = np.linalg.norm(V, axis=0)
    out_tot = np.sqrt(out_hh**2 + out_V**2)
    b_z = b_ih[H:2*H] + b_hh[H:2*H]
    b_r = b_ih[0:H] + b_hh[0:H]
    b_n = b_ih[2*H:3*H]
    b_hn = b_hh[2*H:3*H]
    print(f"\n  Per-unit summary (sorted by out_tot descending):")
    order = np.argsort(-out_tot)
    print("  idx | out_V  out_hh |  in_r   in_z   in_n |   b_r    b_z    b_n   b_hn | diag_r diag_z diag_n")
    for idx in order:
        print(f"  {idx:3d} | {out_V[idx]:6.3f} {out_hh[idx]:6.3f} | "
              f"{in_r[idx]:6.3f} {in_z[idx]:6.3f} {in_n[idx]:6.3f} | "
              f"{b_r[idx]:+6.2f} {b_z[idx]:+6.2f} {b_n[idx]:+6.2f} {b_hn[idx]:+6.2f} | "
              f"{W_hh[idx, idx]:+6.2f} {W_hh[H+idx, idx]:+6.2f} {W_hh[2*H+idx, idx]:+6.2f}")
