# WHY: Diagnose the planted structure precisely: which gate rows are all-zero (constant gates),
# the row spaces of Wr and Wz (rank 16 each) and whether they coincide, and whether Wr/Wz have
# replicated rows or a common low-dimensional sufficient statistic of h. This determines whether
# the sources are exactly equivalent to smaller GRUs.
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

for src in ['A','B']:
    Wih = D[f'{src}_W_ih']; Whh = D[f'{src}_W_hh']
    bih = D[f'{src}_b_ih']; bhh = D[f'{src}_b_hh']
    H = 64
    zrows_ih = np.where(np.linalg.norm(Wih, axis=1) == 0)[0]
    zrows_hh = np.where(np.linalg.norm(Whh, axis=1) == 0)[0]
    print("="*30, src)
    print("zero W_ih rows:", zrows_ih.tolist())
    print("same as zero W_hh rows?", np.array_equal(zrows_ih, zrows_hh))
    # blocks
    for bn, sl in [("r", slice(0,H)), ("z", slice(H,2*H)), ("n", slice(2*H,3*H))]:
        zi = np.linalg.norm(Wih[sl],axis=1)==0
        zh = np.linalg.norm(Whh[sl],axis=1)==0
        print(f"block {bn}: zero-input rows {zi.sum()}/64, zero-recurrent rows {zh.sum()}/64")
        if zi.sum()==64 and zh.sum()==64:
            print(f"   -> {src}: gate {bn} is CONSTANT: sig(b) values in [{np.min(D[f'{src}_b_ih'][sl]):.3f},{np.max(D[f'{src}_b_ih'][sl]):.3f}]")
            print("   b_ir sample:", np.asarray(D[f'{src}_b_ih'][sl])[:5])
    # row spaces of Wr and Wz
    Wr = Whh[:H]; Wz = Whh[H:2*H]
    Ur,Sr,VrT = np.linalg.svd(Wr); Uz,Sz,VzT = np.linalg.svd(Wz)
    Rr = VrT[:16]; Rz = VzT[:16]
    # principal angles between row spaces
    Qr,_ = np.linalg.qr(Rr.T); Qz,_ = np.linalg.qr(Rz.T)
    sv = np.linalg.svd(Qr.T@Qz, compute_uv=False)
    print("principal cosines between row(Wr) and row(Wz):", np.round(sv,6))
    print("singular values Wr (top20):", np.round(Sr[:20],4))
    print("singular values Wz (top20):", np.round(Sz[:20],4))
