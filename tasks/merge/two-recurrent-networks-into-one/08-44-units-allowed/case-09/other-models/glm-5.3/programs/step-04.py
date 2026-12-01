# WHY: Weight-space-only structural reverse engineering: exact singular values of Whn at full
# precision, sparsity/discreteness of the gate row-space bases, per-unit column norms (block
# patterns), per-input-channel norms of W_ih, and counts of exact zeros. This should reveal the
# generator's construction (which determines whether an exact small-GRU emulation exists).
import numpy as np
D = dict(np.load("/work/srcs.npz"))
np.set_printoptions(linewidth=250, suppress=False, precision=10)

def blocks(src):
    Wih=D[f"{src}_W_ih"]; Whh=D[f"{src}_W_hh"]; bih=D[f"{src}_b_ih"]; bhh=D[f"{src}_b_hh"]; V=D[f"{src}_V"]
    H=64
    return dict(Wir=Wih[:H],Wiz=Wih[H:2*H],Win=Wih[2*H:],Whr=Whh[:H],Whz=Whh[H:2*H],Whn=Whh[2*H:],
                bir=bih[:H],biz=bih[H:2*H],bin_=bih[2*H:],bhr=bhh[:H],bhz=bhh[H:2*H],bhn=bhh[2*H:],V=V)

for src in ["A","B"]:
    b=blocks(src)
    print(f"############ {src} ############")
    for nm in ["Whr","Whz","Whn"]:
        M=b[nm]
        s=np.linalg.svd(M,compute_uv=False)
        print(f"{nm}: sv[10:22]={s[10:22]}")
        print(f"{nm}: sv[44:] ={s[44:]}")
        print(f"{nm}: exact zeros in matrix: {int((M==0).sum())}/{M.size}, |M|<1e-12: {int((np.abs(M)<1e-12).sum())}")
    # sparsity of the gate rowspace basis
    for nm in ["Whr","Whz"]:
        U,s,Vt=np.linalg.svd(b[nm],full_matrices=False)
        k=int((s>1e-9*s[0]).sum())
        B=Vt[:k]
        print(f"{nm} rowspace basis ({k}x64): per-row nnz(>1e-8): {[int((np.abs(r)>1e-8).sum()) for r in B]}")
        print(f"   max|B|={np.abs(B).max():.4f}  row norms={np.round(np.linalg.norm(B,axis=1),4)}")
        # orthonormality fine. Check if basis vectors are indicator-like
        for i,r in enumerate(B):
            big=np.abs(r)>0.3
            if big.sum()>0: print(f"   row {i}: entries>0.3 at units {np.where(big)[0]}")
    # column norms per unit
    for nm in ["Whr","Whz","Whn"]:
        cn=np.linalg.norm(b[nm],axis=0)
        print(f"{nm} col norms:", np.round(cn,3))
    vcn=np.linalg.norm(b["V"],axis=0)
    print("V col norms:", np.round(vcn,3))
    # input channel usage
    for nm in ["Wir","Wiz","Win"]:
        cn=np.linalg.norm(b[nm],axis=0)
        print(f"{nm} per-channel norms:", np.round(cn,4))
    print("b_ir:", np.round(b["bir"],3))
    print("b_iz:", np.round(b["biz"],3))
    print("b_in:", np.round(b["bin_"],3))
