# WHY: Examine fine structure: which units have live (data-dependent) r/z gates, the sparsity
# pattern of W_hn (diagonal? block?), constant gate values sig(b) for the zero rows (near 0 or 1
# means near-memoryless or frozen units), and whether units decouple into independent blocks.
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

def sig(u): return 1/(1+np.exp(-u))

for src in ['A','B']:
    Wih = D[f'{src}_W_ih']; Whh = D[f'{src}_W_hh']
    bih = D[f'{src}_b_ih']; bhh = D[f'{src}_b_hh']
    H = 64
    print("="*40, src)
    live_r = np.linalg.norm(Whh[:H],axis=1)>0
    live_z = np.linalg.norm(Whh[H:2*H],axis=1)>0
    live_r_in = np.linalg.norm(Wih[:H],axis=1)>0
    live_z_in = np.linalg.norm(Wih[H:2*H],axis=1)>0
    print("units with live r (recurrent):", np.where(live_r)[0].tolist())
    print("units with live r (input):    ", np.where(live_r_in)[0].tolist())
    print("units with live z (recurrent):", np.where(live_z)[0].tolist())
    print("units with live z (input):    ", np.where(live_z_in)[0].tolist())
    # constant gate values
    const_r = sig(bih[:H] + bhh[:H])
    const_z = sig(bih[H:2*H] + bhh[H:2*H])
    print("const r: min %.4f max %.4f" % (const_r.min(), const_r.max()))
    print("const z: min %.4f max %.4f" % (const_z.min(), const_z.max()))
    print("const z sorted uniq rounded:", np.unique(np.round(const_z,3))[:20])
    print("const r sorted uniq rounded:", np.unique(np.round(const_r,3))[:20])
    # W_hn structure
    Wn = Whh[2*H:]
    nz_per_col = (np.abs(Wn)>0).sum(axis=0)
    nz_per_row = (np.abs(Wn)>0).sum(axis=1)
    print("W_hn nnz per column: min", nz_per_col.min(), "max", nz_per_col.max(), "total", (np.abs(Wn)>0).sum())
    print("W_hn nnz per row: min", nz_per_row.min(), "max", nz_per_row.max())
    # diagonal dominance
    dg = np.abs(np.diag(Wn))
    print("W_hn diag abs: min %.4g max %.4g; offdiag max %.4g" % (dg.min(), dg.max(), np.abs(Wn - np.diag(np.diag(Wn))).max()))
    # V structure
    V = D[f'{src}_V']
    print("V nnz per column:", (np.abs(V)>0).sum(axis=0).tolist()[:70])
    print("V rows nnz:", (np.abs(V)>0).sum(axis=1).tolist())
