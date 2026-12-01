# WHY: Load the source weights and analyze structure: which hidden units are ever "read"
# (nonzero columns in W_hh or V), block ranks, sparsity, zero rows. This reveals whether the
# sources are exactly reducible to fewer units (dropping units that are never read).
import numpy as np, os

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]

def load_all():
    frame = None
    for cand in ['W','w','weights']:
        if cand in globals():
            frame = globals()[cand]; break
    if frame is not None:
        try:
            return {n: np.asarray(frame[n]) for n in names}
        except Exception as e:
            print("global dict failed:", e)
    # try npz/npy files
    for d in ['/work','/','/data']:
        if os.path.isdir(d):
            fl = sorted(os.listdir(d))
            print("dir", d, ":", fl[:60])
    return None

D = load_all()
if D is None:
    print("COULD NOT LOAD ARRAYS")
else:
    for src in ['A','B']:
        Wih = D[f'{src}_W_ih']; Whh = D[f'{src}_W_hh']; V = D[f'{src}_V']
        H = 64
        print("="*30, src)
        print("shapes", Wih.shape, Whh.shape, V.shape)
        cn_hh = np.linalg.norm(Whh, axis=0)
        cn_V  = np.linalg.norm(V, axis=0)
        read_hh = cn_hh > 0; read_V = cn_V > 0
        read = read_hh | read_V
        print("units read by W_hh:", int(read_hh.sum()), " by V:", int(read_V.sum()), " total read:", int(read.sum()))
        print("read indices:", np.where(read)[0].tolist())
        for nm, M in [("Wr",Whh[:H]),("Wz",Whh[H:2*H]),("Wn",Whh[2*H:]),
                      ("Wih_r",Wih[:H]),("Wih_z",Wih[H:2*H]),("Wih_n",Wih[2*H:]),("V",V)]:
            sv = np.linalg.svd(M, compute_uv=False)
            r = int((sv > 1e-10*max(sv[0],1)).sum())
            print(f"{nm}: rank={r} top sv={sv[0]:.4g} smallest={sv[-1]:.4g}")
        rown_ih = np.linalg.norm(Wih,axis=1); rown_hh = np.linalg.norm(Whh,axis=1)
        print("zero rows W_ih:", int((rown_ih==0).sum()), " zero rows W_hh:", int((rown_hh==0).sum()))
        print("cn_hh nonzero:", cn_hh[read_hh].size, "min/max of nonzero:", cn_hh[read_hh].min() if read_hh.any() else None, cn_hh.max())
        print("cn_V nonzero:", cn_V[read_V].size)
