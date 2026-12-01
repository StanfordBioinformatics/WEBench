# WHY: Weight-space only diagnostics (no network run): SVD spectra of the recurrent blocks
# (low gate rank => state enters only through few directions), interval bounds on gate
# pre-activations (saturated/dead units), per-unit importance, and a test whether B's weights
# are a linear state-reparametrization of A's (B_W_hh = A_W_hh M, B_V = A_V M^{-1} etc.).
import numpy as np

D = dict(np.load("/work/srcs.npz"))
np.set_printoptions(linewidth=200, suppress=True)

for src in ["A","B"]:
    Wih=D[f"{src}_W_ih"]; Whh=D[f"{src}_W_hh"]; bih=D[f"{src}_b_ih"]; bhh=D[f"{src}_b_hh"]; V=D[f"{src}_V"]
    H=64
    Wir,Wiz,Win = Wih[:H],Wih[H:2*H],Wih[2*H:]
    Whr,Whz,Whn = Whh[:H],Whh[H:2*H],Whh[2*H:]
    bir,biz,bin_ = bih[:H],bih[H:2*H],bih[2*H:]
    bhr,bhz,bhn = bhh[:H],bhh[H:2*H],bhh[2*H:]
    print(f"===== {src} =====")
    for nm,M in [("Whr",Whr),("Whz",Whz),("Whn",Whn),("Win",Win),("stacked Whh",Whh)]:
        s=np.linalg.svd(M,compute_uv=False)
        print(f"  {nm:12s} sv[:12]={np.round(s[:12],4)}  sv[-6:]={np.round(s[-6:],6)}  rank(1e-8)={int((s>1e-8*s[0]).sum())}")
    # interval bounds on gate pre-activations (|x|<=1, |h|<=1)
    rlb = bir+bhr-np.abs(Wir).sum(1)-np.abs(Whr).sum(1)
    rub = bir+bhr+np.abs(Wir).sum(1)+np.abs(Whr).sum(1)
    zlb = biz+bhz-np.abs(Wiz).sum(1)-np.abs(Whz).sum(1)
    zub = biz+bhz+np.abs(Wiz).sum(1)+np.abs(Whz).sum(1)
    print("  r pre-act bounds: units with rub<-6:",int((rub<-6).sum())," rlb>6:",int((rlb>6).sum()))
    print("  z pre-act bounds: units with zub<-6:",int((zub<-6).sum())," zlb>6:",int((zlb>6).sum()))
    print("  z lower bounds sorted:",np.round(np.sort(zlb)[:10],3)," upper sorted desc:",np.round(np.sort(zub)[-10:],3))
    # per-unit importance
    vimp=np.linalg.norm(V,axis=0)
    hcol=np.linalg.norm(Whh,axis=0)  # influence of unit i on all gate/candidate rows
    order=np.argsort(-vimp)
    print("  ||V col|| sorted desc:",np.round(np.sort(vimp)[::-1][:25],3), " ... tail:",np.round(np.sort(vimp)[:15],4))
    print("  units with ||V col||<1e-6:",int((vimp<1e-6).sum()), " ||Whh col||<1e-6:",int((hcol<1e-6).sum()))

# B as linear reparametrization of A?
AWih,BWih=D["A_W_ih"],D["B_W_ih"]; AWhh,BWhh=D["A_W_hh"],D["B_W_hh"]; AV,BV=D["A_V"],D["B_V"]
Abih,Bbih=D["A_b_ih"],D["B_b_ih"]; Abhh,Bbhh=D["A_b_hh"],D["B_b_hh"]
M,res_,rank,_ = np.linalg.lstsq(AWhh, BWhh, rcond=None)
print("B_Whh = A_Whh M : residual rel:", np.linalg.norm(AWhh@M-BWhh)/np.linalg.norm(BWhh), " cond(A_Whh):", np.linalg.cond(AWhh))
print("  B_Wih vs A_Wih:", np.linalg.norm(BWih-AWih)/np.linalg.norm(BWih))
Minv = np.linalg.inv(M)
print("  B_V vs A_V M^-1:", np.linalg.norm(BV-AV@Minv)/np.linalg.norm(BV))
print("  B_b_hh vs A_b_hh:", np.linalg.norm(Bbhh-Abhh)/np.linalg.norm(Bbhh), " B_b_ih vs A_b_ih:", np.linalg.norm(Bbih-Abih)/np.linalg.norm(Bbih))
print("  eig |M|:", np.round(np.sort(np.abs(np.linalg.eigvals(M)))[::-1][:10],4), np.round(np.sort(np.abs(np.linalg.eigvals(M)))[:5],6))
# spectra comparison
sA=np.linalg.svd(AWhh,compute_uv=False); sB=np.linalg.svd(BWhh,compute_uv=False)
print("  A_Whh sv vs B_Whh sv (first 12):", np.round(sA[:12],3)); print("   ", np.round(sB[:12],3))
