# WHY: Load the source weights and analyze their structure: which hidden units are ever "read"
# (nonzero columns in W_hh or V), block ranks, sparsity, and zero rows. This tells us whether
# the sources are exactly reducible to fewer units (dropping units that are never read).
import numpy as np, os

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]

def load_all():
    # try global W dict-like
    for cand in ['W','w','weights','W_']:
        g = globals()
        if cand in g:
            Wd = g[cand]
            try:
                return {n: np.asarray(Wd[n]) for n in names}
            except Exception as e:
                print("dict", cand, "failed:", e)
    # try files
    for d in ['/work','.','/data']:
        if os.path.isdir(d):
            print(d, sorted(os.listdir(d))[:50])
    return None

D = load_all()
if D is None:
    print("COULD NOT LOAD")
else:
    for src in ['A','B']:
        Wih = D[f'{src}_W_ih']; Whh = D[f'{src}_W_hh']; V = D[f'{src}_V']
        H = 64
        print("="*30, src)
        print("shapes", Wih.shape, Whh.shape, V.shape)
        # column norms of W_hh (influence of each hidden unit on gates) and V
        cn_hh = np.linalg.norm(Whh, axis=0)
        cn_V  = np.linalg.norm(V, axis=0)
        read_hh = cn_hh > 0; read_V = cn_V > 0
        read = read_hh | read_V
        print("units read by W_hh:", read_hh.sum(), " by V:", read_V.sum(), " total read:", read.sum())
        print("read indices:", np.where(read)[0].tolist())
        # ranks of blocks
        for nm, M in [("Wr",Whh[:H]),("Wz",Whh[H:2*H]),("Wn",Whh[2*H:]),
                      ("Wih_r",Wih[:H]),("Wih_z",Wih[H:2*H]),("Wih_n",Wih[2*H:]),("V",V)]:
            r = np.linalg.matrix_rank(M)
            sv = np.linalg.svd(M, compute_uv=False)
            print(f"{nm}: rank={r} top sv={sv[0]:.4g} smallest={sv[-1]:.4g}")
        # zero rows in W_ih / b (dead input weights) and zero rows in W_hh
        rown_ih = np.linalg.norm(Wih,axis=1); rown_hh = np.linalg.norm(Whh,axis=1)
        print("zero rows W_ih:", (rown_ih==0).sum(), " zero rows W_hh:", (rown_hh==0).sum())
        print("cn_hh sorted:", np.sort(cn_hh)[::-1][:8], "...", np.sort(cn_hh)[:70].sum())
        print("nonzero cn_hh values:", cn_hh[read_hh][:10])
