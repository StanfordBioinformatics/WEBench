# WHY: Reorder units into core (16 live-gate) and noncore (48) and print the exact sparsity
# pattern of W_hn, W_in and V. This identifies the computational graph: whether noncore units
# are memoryless features of the core state (which would allow exact compression) or a
# genuinely recurrent bulk.
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

for src in ['A','B']:
    Wih = D[f'{src}_W_ih']; Whh = D[f'{src}_W_hh']
    H = 64
    core = np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    order = np.concatenate([core, non])
    Wn = Whh[2*H:][np.ix_(order, order)]
    Win = Wih[2*H:][order]
    V = D[f'{src}_V'][:, order]
    print("="*40, src)
    print("W_hn sparsity (rows=core16|noncore48, cols=core16|noncore48):")
    P = (np.abs(Wn) > 0).astype(int)
    print("  core-core block nnz:", P[:16,:16].sum(), "/256")
    print("  core-non  block nnz:", P[:16,16:].sum(), "/768")
    print("  non-core  block nnz:", P[16:,:16].sum(), "/768")
    print("  non-non  block nnz:", P[16:,16:].sum(), "/2304")
    print("  per-row nnz:", P.sum(axis=1).tolist())
    print("Win sparsity per row (same order):", (np.abs(Win)>0).sum(axis=1).tolist())
    print("V cols for core:", np.linalg.norm(V[:,:16],axis=0).round(4).tolist())
    print("V cols for noncore: nonzero count", (np.linalg.norm(V[:,16:],axis=0)>0).sum())
    # check core rows of W_hn: do they read noncore columns?
    print("core rows read noncore?", np.abs(Whh[2*H:][np.ix_(core, non)]).max())
    # z/r blocks: core rows read which columns?
    Wr = Whh[:H][np.ix_(core, order)]
    print("Wr (core rows) col-support core:", (np.abs(Wr[:,:16])>0).sum(), "noncore:", (np.abs(Wr[:,16:])>0).sum())
    # any zero columns in r/z blocks?
    zc_r = np.where(np.linalg.norm(Whh[:H],axis=0)==0)[0]
    zc_z = np.where(np.linalg.norm(Whh[H:2*H],axis=0)==0)[0]
    print("zero columns in Wr block:", zc_r.tolist()[:20], " count", len(zc_r))
    print("zero columns in Wz block:", zc_z.tolist()[:20], " count", len(zc_z))
