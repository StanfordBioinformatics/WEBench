# WHY: Weight-space structural analysis only. Full singular spectra of every recurrent block,
# numerical ranks at several thresholds, and principal angles between row/column spaces of the
# r, z, n blocks within each source and across sources (A vs B). If the h-dependence of all
# blocks is (numerically) low-dimensional and possibly shared between A and B, a compact
# exact/near-exact merge may exist.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
np.set_printoptions(linewidth=250, suppress=True)

def blocks(src):
    Wih=D[f"{src}_W_ih"]; Whh=D[f"{src}_W_hh"]; bih=D[f"{src}_b_ih"]; bhh=D[f"{src}_b_hh"]; V=D[f"{src}_V"]
    H=64
    return dict(Wir=Wih[:H],Wiz=Wih[H:2*H],Win=Wih[2*H:],Whr=Whh[:H],Whz=Whh[H:2*H],Whn=Whh[2*H:],
                bir=bih[:H],biz=bih[H:2*H],bin_=bih[2*H:],bhr=bhh[:H],bhz=bhh[H:2*H],bhn=bhh[2*H:],V=V)

def rowbasis(M, tol):
    U,s,Vt = np.linalg.svd(M, full_matrices=False)
    k = int((s > tol*s[0]).sum()); return Vt[:k], s, k

for src in ["A","B"]:
    b = blocks(src)
    print(f"########## {src} ##########")
    for nm in ["Whr","Whz","Whn"]:
        s = np.linalg.svd(b[nm], compute_uv=False)
        print(f"{nm} full sv:"); print(np.round(s,4))
    s = np.linalg.svd(b["Whr"]@b["Whr"].T, compute_uv=False)**0.5
    for tol in [1e-1,1e-2,1e-3,1e-4]:
        pass
    st = np.linalg.svd(np.vstack([b["Whr"],b["Whz"],b["Whn"]]), compute_uv=False)
    print("stacked Whh sv:"); print(np.round(st,4))
    for tol in [1e-1,1e-2,1e-3,1e-4,1e-5]:
        print(f"  stacked rank at rel tol {tol}: r={int((st>tol*st[0]).sum())}, Whr={int((np.linalg.svd(b['Whr'],compute_uv=False)>tol*427).sum())}")
    # row spaces
    Rr,sr,kr = rowbasis(b["Whr"],1e-9); Rz,sz,kz = rowbasis(b["Whz"],1e-9); Rn,sn,kn = rowbasis(b["Whn"],1e-9)
    print("exact-ish ranks:", kr,kz,kn)
    def angles(B1,B2):
        M = B1@B2.T; sv = np.linalg.svd(M, compute_uv=False); return np.round(np.degrees(np.arccos(np.clip(sv,-1,1))),2)
    print("principal angles rowspace(Whr) vs rowspace(Whz):", angles(Rr,Rz))
    print("principal angles rowspace(Whr) vs rowspace(Whn):", angles(Rr,Rn))
    print("principal angles rowspace(Whz) vs rowspace(Whn):", angles(Rz,Rn))
    # is rowspace(V) inside rowspace(Whh)?
    Rall,_,ka = rowbasis(np.vstack([b["Whr"],b["Whz"],b["Whn"]]),1e-9)
    Vn = b["V"]/np.linalg.norm(b["V"],axis=1,keepdims=True)
    proj = Vn@Rall.T@Rall
    print("||V - proj onto rowspace(Whh)||_F rel:", np.linalg.norm(b["V"]-proj@Rall)/np.linalg.norm(b["V"]))
    # column space of Whh: which state directions drive gates
    C = np.linalg.svd(b["Whr"],full_matrices=False)[2]  # rowspace basis
    print("b_hn:", np.round(b["bhn"],4))
    print("b_hr min/max:", b["bhr"].min(), b["bhr"].max(), " b_hz min/max:", b["bhz"].min(), b["bhz"].max())
    print("b_in min/max:", b["bin_"].min(), b["bin_"].max())
    # relative scale: ||W_hr h|| vs ||W_ir x||
    print("||Wir||_F=%.3f ||Whr||_F=%.3f ||Win||_F=%.3f ||Whn||_F=%.3f" % (
        np.linalg.norm(b["Wir"]),np.linalg.norm(b["Whr"]),np.linalg.norm(b["Win"]),np.linalg.norm(b["Whn"])))

# cross-source subspace angles
bA, bB = blocks("A"), blocks("B")
for nm in ["Whr","Whz","Whn"]:
    BA,sA,_ = rowbasis(bA[nm],1e-9); BB,sB,_ = rowbasis(bB[nm],1e-9)
    M = BA@BB.T; sv=np.linalg.svd(M,compute_uv=False)
    print(f"cross A/B rowspace({nm}): angles(deg)={np.round(np.degrees(np.arccos(np.clip(sv,-1,1))),2)}")
