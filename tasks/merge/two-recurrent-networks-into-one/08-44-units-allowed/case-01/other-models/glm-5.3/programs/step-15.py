# WHY: The merged network needs 44 = (shared reservoir) + (A core) + (B core). I test exact
# compressibility of the cores: the rank of the stacked readers of the core state
# [W_rc; W_zc; W_nc; V_c] (52x16) and of each 16x16 block — a rank-14 stack would allow
# 16+14+14 = 44 exactly. Also: near-duplicate rows/columns, exact reachability/observability
# ranks of the reservoir with full-precision singular values (to confirm degree 16 vs 12),
# and eigenvalue spectra of the two reservoirs (are they the same system?).
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

for src in ['A','B']:
    Wih=D[f'{src}_W_ih']; Whh=D[f'{src}_W_hh']; bih=D[f'{src}_b_ih']; bhh=D[f'{src}_b_hh']
    H=64
    core = np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    print("="*30, src)
    # readers of core state
    Rstack = np.vstack([Whh[:H][:,core], Whh[H:2*H][:,core], Whh[2*H:][:,core], D[f'{src}_V'][:,core]])
    sv = np.linalg.svd(Rstack, compute_uv=False)
    print("stacked core-reader sv:", np.array2string(sv, precision=4, suppress_small=False))
    for nm, M in [("W_rc",Whh[:H][:,core]),("W_zc",Whh[H:2*H][:,core]),("W_nc",Whh[2*H:][:,core]),("V_c",D[f'{src}_V'][:,core])]:
        s = np.linalg.svd(M, compute_uv=False)
        print(f"  {nm} sv:", np.array2string(s, precision=4))
    # duplicate columns in reader stack? compare column-pair angles
    Q,_ = np.linalg.qr(Rstack.T)
    G = Q.T@Q if False else None
    # pairwise correlation of reader columns
    C = Rstack / (np.linalg.norm(Rstack,axis=0)+1e-30)
    Cc = C.T@C
    np.fill_diagonal(Cc, 0)
    print("max |col corr| in reader stack:", np.abs(Cc).max())
    # reservoir: precise reachability sv
    sz = 1/(1+np.exp(-(bih[H:2*H][non]+bhh[H:2*H][non])))
    sr = 1/(1+np.exp(-(bih[:H][non]+bhh[:H][non])))
    Wnn = Whh[2*H:][np.ix_(non,non)]
    A = np.diag(sz) + ((1-sz)*sr)[:,None]*Wnn
    Bm = (1-sz)[:,None]*Wih[2*H:][non]
    M = np.vstack([Whh[:H][np.ix_(core,non)], Whh[H:2*H][np.ix_(core,non)],
                   Whh[2*H:][np.ix_(core,non)], D[f'{src}_V'][:,non]])
    # reachability: sv of [B, AB, ..., A^47 B]
    R = Bm.copy()
    Ak = np.eye(48)
    cols = [Bm]
    for k in range(1, 60):
        Ak = Ak@A
        cols.append(Ak@Bm)
    Rmat = np.hstack(cols)
    s_r = np.linalg.svd(Rmat, compute_uv=False)
    print("reachability sv (first 20, full precision):", np.array2string(s_r[:20], precision=4))
    print("reachability sv [12..20] scientific:", np.array2string(s_r[12:20], precision=3))
    # observability sv
    O = M.copy(); rows=[M]
    Ak=np.eye(48)
    for k in range(1,60):
        Ak=Ak@A; rows.append(M@Ak)
    Omat = np.vstack(rows)
    s_o = np.linalg.svd(Omat, compute_uv=False)
    print("observability sv (first 20):", np.array2string(s_o[:20], precision=4))
    # eigenvalues of A sorted
    ev = np.linalg.eigvals(A)
    print("A eigvals (real part, sorted by |.|):", np.array2string(np.sort(np.abs(ev))[::-1][:48], precision=4, max_line_width=200))
    np.savez(f'/work/{src}_core_res.npz', core=core, non=non)
