# WHY: Compare adjacent-layer weight Grams and their leading subspaces as a possible healthy reference for fc1.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; F=W["conv6_w"]; b=W["conv6_b"]
H=A.T@A
n=128
e=np.ones(n)/np.sqrt(n);P=np.eye(n)-np.outer(e,e)
refs={
    "flat":F.reshape(n,-1)@F.reshape(n,-1).T,
    "summed_kernel":F.sum((2,3))@F.sum((2,3)).T,
    "center_kernel":F[:,:,3,0]@F[:,:,3,0].T,
}
off=~np.eye(n,dtype=bool)
print("fc1 Gram spectrum",np.linalg.eigvalsh(H)[::-1][:15])
print("fc1 common-mode energy",e@H@e,"total",np.trace(H))
for name,G in refs.items():
    print("\nREFERENCE",name)
    print("spectrum",np.linalg.eigvalsh(G)[::-1][:15])
    print("common-mode energy",e@G@e,"total",np.trace(G))
    for nm,Q in [("raw",G),("normalized",G/np.sqrt(np.outer(G.diagonal(),G.diagonal())))]:
        X=np.column_stack([Q[off],np.ones(off.sum())])
        coef=np.linalg.lstsq(X,H[off],rcond=None)[0]
        R=H-coef[0]*Q-coef[1]*np.ones_like(H)
        print(nm,"offdiag corr/scale/intercept/resid",np.corrcoef(Q[off],H[off])[0,1],coef,np.std(R[off]))
        print("residual eigenvalues",np.r_[np.linalg.eigvalsh(R)[:4],np.linalg.eigvalsh(R)[-6:]])
    Gp=P@G@P;Hp=P@H@P
    print("centered offdiag correlation",np.corrcoef(Gp[off],Hp[off])[0,1])
    k=np.sum(Gp[off]*Hp[off])/np.sum(Gp[off]**2)
    print("centered scale",k,"mean cross corr",np.corrcoef(P@H@e,P@G@e)[0,1])
    sh,Vh=np.linalg.eigh(Hp);sg,Vg=np.linalg.eigh(Gp)
    Vh=Vh[:,-12:];Vg=Vg[:,-12:]
    print("top12 subspace cosines",np.linalg.svd(Vh.T@Vg,compute_uv=False))
    print("common cross norm H,G scaled",np.linalg.norm(P@H@e),k*np.linalg.norm(P@G@e))
# Compare last-convolution bias and attention directions with the common mode.
print("conv6 bias mean/std",b.mean(),b.std())
print("fc1 Gram common-mode correlations with conv6 bias, attn_q:",np.corrcoef([H@e,b,W["attn_q"]]))
np.savez("/work/weight_geometry.npz",A=A,H=H,**refs)
