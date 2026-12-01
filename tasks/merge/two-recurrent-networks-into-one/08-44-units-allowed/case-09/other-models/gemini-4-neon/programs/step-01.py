# WHY: Inspect structure, norms, biases, singular values, and sparsity of source networks A and B weights.
import numpy as np

print("Type of W:", type(W))
if isinstance(W, dict):
    keys = sorted(W.keys())
else:
    keys = [k for k in dir(W) if not k.startswith('_')]
print("Keys:", keys)

def get(name):
    return W[name] if isinstance(W, dict) else getattr(W, name)

for prefix in ['A', 'B']:
    W_ih = get(f'{prefix}_W_ih')
    W_hh = get(f'{prefix}_W_hh')
    b_ih = get(f'{prefix}_b_ih')
    b_hh = get(f'{prefix}_b_hh')
    V = get(f'{prefix}_V')
    c = get(f'{prefix}_c')
    print(f"\n=== Network {prefix} ===")
    for nm, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
        print(f"  {nm:5s} shape={arr.shape} dtype={arr.dtype} norm={np.linalg.norm(arr):.4f} "
              f"min={arr.min():.4f} max={arr.max():.4f} zeros={np.sum(arr==0)}/{arr.size}")
    
    H = 64
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    
    b_r = b_ir + b_hr
    b_z = b_iz + b_hz
    print(f"  b_r quantiles: {np.quantile(b_r, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).round(3)}")
    print(f"  b_z quantiles: {np.quantile(b_z, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).round(3)}")
    print(f"  b_in quantiles: {np.quantile(b_in, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).round(3)}")
    print(f"  b_hn quantiles: {np.quantile(b_hn, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).round(3)}")
    
    # Per-unit norms: incoming (rows) and outgoing (cols)
    in_r = np.linalg.norm(W_ir, axis=1)
    in_z = np.linalg.norm(W_iz, axis=1)
    in_n = np.linalg.norm(W_in, axis=1)
    rec_in_r = np.linalg.norm(W_hr, axis=1)
    rec_in_z = np.linalg.norm(W_hz, axis=1)
    rec_in_n = np.linalg.norm(W_hn, axis=1)
    
    out_r = np.linalg.norm(W_hr, axis=0)
    out_z = np.linalg.norm(W_hz, axis=0)
    out_n = np.linalg.norm(W_hn, axis=0)
    out_V = np.linalg.norm(V, axis=0)
    
    print("  Unit outgoing norms (V, W_hr col, W_hz col, W_hn col) sorted by total outgoing:")
    tot_out = np.sqrt(out_r**2 + out_z**2 + out_n**2 + out_V**2)
    tot_in = np.sqrt(in_r**2 + in_z**2 + in_n**2 + rec_in_r**2 + rec_in_z**2 + rec_in_n**2)
    order = np.argsort(tot_out)
    for idx in order[:25]:
        print(f"    u={idx:2d}: tot_out={tot_out[idx]:.4f} (V={out_V[idx]:.4f}, hr={out_r[idx]:.4f}, hz={out_z[idx]:.4f}, hn={out_n[idx]:.4f}) | "
              f"in_n={in_n[idx]:.4f}, rec_n={rec_in_n[idx]:.4f}, b_z={b_z[idx]:.3f}, b_r={b_r[idx]:.3f}, b_in={b_in[idx]:.3f}, b_hn={b_hn[idx]:.3f}")
    print(f"  Total outgoing norm distribution (all 64): min={tot_out.min():.4f}, p25={np.percentile(tot_out,25):.4f}, med={np.median(tot_out):.4f}, max={tot_out.max():.4f}")
    print(f"  Singular values of W_hh (top 15 & bottom 15):")
    sv = np.linalg.svd(W_hh, compute_uv=False)
    print("    top 15:", np.round(sv[:15], 4))
    print("    15..45:", np.round(sv[15:45], 4))
    print("    45..64:", np.round(sv[45:], 4))
    print(f"  Singular values of W_ih:", np.round(np.linalg.svd(W_ih, compute_uv=False), 4))
    print(f"  Singular values of V:", np.round(np.linalg.svd(V, compute_uv=False), 4))
