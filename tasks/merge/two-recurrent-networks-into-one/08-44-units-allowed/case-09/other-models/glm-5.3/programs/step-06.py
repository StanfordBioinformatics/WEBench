# WHY: Weight-space forensics with guards: find zero rows per block, identify weak units,
# and test whether the strong units' gate rows are positive multiples of a small shared basis
# (structure that a compact merged GRU could exploit exactly).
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
    zr={nm:int((np.linalg.norm(b[nm],axis=1)==0).sum()) for nm in ["Whr","Whz","Whn"]}
    print("zero rows per block:", zr)
    for nm in ["Whr","Whz","Whn"]:
        M=b[nm]; rn=np.linalg.norm(M,axis=1)
        print(f"{nm} row norms: sorted tail:", np.round(np.sort(rn)[:20],4), " head:", np.round(np.sort(rn)[-5:],3))
    wcol=np.linalg.norm(b["Whr"],axis=0)
    weak=np.where(wcol<3)[0]; strong=np.where(wcol>=3)[0]
    print("weak units (Whr col norm<3):", weak, "n=",len(weak))
    print("weak unit Whz col norms:", np.round(np.linalg.norm(b["Whz"],axis=0)[weak],3))
    print("weak unit Whn col norms:", np.round(np.linalg.norm(b["Whn"],axis=0)[weak],3))
    print("weak unit V col norms:", np.round(np.linalg.norm(b["V"],axis=0)[weak],3))
    print("weak unit Wir/Wiz/Win row norms:", np.round(np.linalg.norm(b["Wir"],axis=1)[weak],3),
          np.round(np.linalg.norm(b["Wiz"],axis=1)[weak],3), np.round(np.linalg.norm(b["Win"],axis=1)[weak],3))
    # rowspace basis of Whr restricted to strong rows
    Ms=b["Whr"][strong]
    U,s,Vt=np.linalg.svd(Ms); r=int((s>1e-9*s[0]).sum())
    print("rank(Whr[strong]) =", r, " sv:", np.round(s[:r],3))
    P=Vt[:r]
    print("P col norms (weak coords):", np.round(np.linalg.norm(P,axis=0)[weak],4))
    # exact multiple test: is each strong row of Whr = c * P_k for some k?
    Rn=Ms/np.linalg.norm(Ms,axis=1,keepdims=True)
    C=np.abs(Rn@P.T)
    print("max |row.P| per strong row (1 => row is ±a basis vec):", np.round(C.max(axis=1),6))
    print("counts of rows with max>=1-1e-9:", int((C.max(axis=1)>=1-1e-9).sum()), "of", len(strong))
    # Whz strong rows vs P
    Mz=b["Whz"][strong]
    Rnz=Mz/np.linalg.norm(Mz,axis=1,keepdims=True)
    Cz=np.abs(Rnz@P.T)
    print("Whz strong rows in span(P)? max|row.P|:", np.round(Cz.max(axis=1),6), " count>=1-1e-9:", int((Cz.max(axis=1)>=1-1e-9).sum()))
    # Whn strong rows
    Mn=b["Whn"][strong]
    Rnn=Mn/np.linalg.norm(Mn,axis=1,keepdims=True)
    Cn=np.abs(Rnn@P.T)
    print("Whn strong rows: max|row.P| dist to 1:", np.round(np.sort(np.abs(Cn.max(axis=1)-1))[:10],8))
    # number of distinct basis vectors used
    idx=C.argmax(axis=1)
    print("basis usage counts (Whr rows):", np.bincount(idx,minlength=r))
