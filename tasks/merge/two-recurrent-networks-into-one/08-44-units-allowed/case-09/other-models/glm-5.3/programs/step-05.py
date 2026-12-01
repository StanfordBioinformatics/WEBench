# WHY: Weight-space structural forensics to identify the generator's construction:
# nnz per row/column of each recurrent block, row-direction clustering of W_hr/W_hz (if the 64 rows
# span only 16 directions, the state is read through a 16-dim "bus"), structure of the shared
# rowspace basis P, residual of W_hn outside the bus rowspace, and entry quantization.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
np.set_printoptions(linewidth=250, suppress=True, precision=6)

def blocks(src):
    Wih=D[f"{src}_W_ih"]; Whh=D[f"{src}_W_hh"]; bih=D[f"{src}_b_ih"]; bhh=D[f"{src}_b_hh"]; V=D[f"{src}_V"]
    H=64
    return dict(Wir=Wih[:H],Wiz=Wih[H:2*H],Win=Wih[2*H:],Whr=Whh[:H],Whz=Whh[H:2*H],Whn=Whh[2*H:],
                bir=bih[:H],biz=bih[H:2*H],bin_=bih[2*H:],bhr=bhh[:H],bhz=bhh[H:2*H],bhn=bhh[2*H:],V=V)

for src in ["A","B"]:
    b=blocks(src)
    print(f"################ {src} ################")
    for nm in ["Whr","Whz","Whn"]:
        M=b[nm]
        rz=(M!=0).sum(1); cz=(M!=0).sum(0)
        print(f"{nm}: row nnz unique {np.unique(rz)}, col nnz unique {np.unique(cz)}")
    # row direction clustering for Whr and Whz
    def classes(M):
        R = M / np.linalg.norm(M,axis=1,keepdims=True)
        C = np.abs(R@R.T)
        remaining=set(range(M.shape[0])); cls=[]
        while remaining:
            i=min(remaining); grp=[j for j in remaining if C[i,j]>1-1e-9]
            cls.append(sorted(grp)); remaining-=set(grp)
        return cls
    cr = classes(b["Whr"]); cz2 = classes(b["Whz"])
    print("Whr row-direction classes:", len(cr), "sizes:", sorted([len(c) for c in cr],reverse=True))
    print("Whz row-direction classes:", len(cz2), "sizes:", sorted([len(c) for c in cz2],reverse=True))
    print("Whr class members:", cr)
    # check whether each class shares the same support and pure scaling
    for ci,cls in enumerate(cr[:3]):
        i=cls[0]; sup=set(np.where(b["Whr"][i]!=0)[0])
        ok=all(set(np.where(b["Whr"][j]!=0)[0])==sup for j in cls)
        print(f"  Whr class {ci}: same support={ok}, support={sorted(sup)}")
        v=b["Whr"][i]; print("   scales d_i/d_0:", [round(float(b["Whr"][j]@v/(v@v)),6) for j in cls])
    # shared rowspace: get P from Whr SVD, check row sparsity of P
    U,s,Vt=np.linalg.svd(b["Whr"]); r=int((s>1e-9*s[0]).sum())
    P=Vt[:r]
    print("P (rowspace basis) row nnz at tol 1e-8:", [(int((np.abs(P[k])>1e-8).sum()), int((np.abs(P[k])>1e-6).sum()), int((np.abs(P[k])>1e-3).sum())) for k in range(r)])
    # project Whn rows off the bus rowspace
    Pr = P.T@P
    res = b["Whn"] - b["Whn"]@Pr
    print("||Whn - Whn proj_bus||_F / ||Whn||_F =", np.linalg.norm(res)/np.linalg.norm(b["Whn"]))
    resz = b["Whz"] - b["Whz"]@Pr
    print("||Whz - Whz proj_bus||_F / ||Whz||_F =", np.linalg.norm(resz)/np.linalg.norm(b["Whz"]))
    # column norms of P on weak vs strong coords
    cn = np.linalg.norm(P,axis=0)
    print("P column norms:", np.round(cn,4))
    # quantization check
    for nm in ["Whr","Whz","Whn","Wir","Win"]:
        v=np.abs(b[nm][b[nm]!=0])
        print(f"{nm}: nonzero |entries| min={v.min():.6g} max={v.max():.6g}; sample={np.sort(v)[:8]}")
    # weak vs strong unit own-row magnitudes
    wcol=np.linalg.norm(b["Whr"],axis=0); weak=np.where(wcol<3)[0]; strong=np.where(wcol>=3)[0]
    print("weak units:",weak, " n=",len(weak))
    for nm in ["Wir","Wiz","Win"]:
        print(f"{nm} row norms weak: {np.round(np.linalg.norm(b[nm][weak],axis=1),3)}")
        print(f"{nm} row norms strong mean: {np.round(np.linalg.norm(b[nm][strong],axis=1).mean(),3)}")
    print("V rows:"); print(np.round(b["V"][:,weak],4))
    print("V row norms:", np.linalg.norm(b["V"],axis=1))
