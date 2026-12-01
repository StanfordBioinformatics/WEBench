# WHY: Determine the exact block/sparsity structure of A and B partitioned into the two unit groups.
import numpy as np

for prefix in ['A', 'B']:
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    H = 64
    
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    
    tot_out = np.sqrt(np.sum(W_hh**2, axis=0) + np.sum(V**2, axis=0))
    S = np.where(tot_out < 20)[0]   # small outgoing (16 in A, 14 in B)
    L = np.where(tot_out >= 20)[0]  # large outgoing (48 in A, 50 in B)
    print(f"\n=== Network {prefix}: |S|={len(S)}, |L|={len(L)} ===")
    print("  S indices:", S.tolist())
    print("  L indices:", L.tolist())
    
    print("  W_ih blocks (norm, exact_zeros/size):")
    for gname, M in [('r', W_ir), ('z', W_iz), ('n', W_in)]:
        for grp_name, idx in [('S', S), ('L', L)]:
            sub = M[idx]
            print(f"    W_i{gname}[{grp_name}]: shape={sub.shape}, norm={np.linalg.norm(sub):.6f}, "
                  f"maxabs={np.max(np.abs(sub)):.6f}, zeros={np.sum(sub==0)}/{sub.size}")
            
    print("  W_hh blocks (norm, maxabs, exact_zeros/size):")
    for gname, M in [('r', W_hr), ('z', W_hz), ('n', W_hn)]:
        for rname, ridx in [('S', S), ('L', L)]:
            for cname, cidx in [('S', S), ('L', L)]:
                sub = M[np.ix_(ridx, cidx)]
                print(f"    W_h{gname}[{rname},{cname}]: shape={sub.shape}, norm={np.linalg.norm(sub):.6f}, "
                      f"maxabs={np.max(np.abs(sub)):.6f}, zeros={np.sum(sub==0)}/{sub.size}")
                
    print("  V blocks:")
    for cname, cidx in [('S', S), ('L', L)]:
        sub = V[:, cidx]
        print(f"    V[:,{cname}]: norm={np.linalg.norm(sub):.6f}, maxabs={np.max(np.abs(sub)):.6f}")

    print("  Biases for S vs L:")
    for bname, bv in [('b_ir', b_ir), ('b_hr', b_hr), ('b_r', b_ir+b_hr),
                      ('b_iz', b_iz), ('b_hz', b_hz), ('b_z', b_iz+b_hz),
                      ('b_in', b_in), ('b_hn', b_hn), ('b_in+b_hn', b_in+b_hn)]:
        print(f"    {bname:10s}: S maxabs={np.max(np.abs(bv[S])):.4f} (min={bv[S].min():.3f}, max={bv[S].max():.3f}) | "
              f"L maxabs={np.max(np.abs(bv[L])):.4f} (min={bv[L].min():.3f}, max={bv[L].max():.3f})")
