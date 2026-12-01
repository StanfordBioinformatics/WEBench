# WHY: Derive constant-gate linear operators from weights and inspect their reducible modes.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz"); save={}
sig=lambda x:(1+np.tanh(x/2))/2
for p in ("A","B"):
    I=S[p+"_W_ih"].reshape(3,64,8); R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    d=np.where(np.any(I[:2]!=0,axis=(0,2)) | np.any(R[:2]!=0,axis=(0,2)))[0]
    a=np.setdiff1d(np.arange(64),d)
    r=sig(bi[0,a]+bh[0,a]); z=sig(bi[1,a]+bh[1,a])
    L=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(a,a)]
    U=(1-z)[:,None]*I[2,a]
    f=(1-z)*(bi[2,a]+r*bh[2,a])
    O=np.concatenate([R[g][np.ix_(d,a)] for g in range(3)]+[S[p+"_V"][:,a]],axis=0)
    for name,val in (("d",d),("a",a),("r",r),("z",z),("L",L),("U",U),("f",f),("O",O)):
        save[p+"_"+name]=val
    print("\nSOURCE",p,"aux dimensions",len(a))
    print("L singular values",np.round(la.svdvals(L),7))
    eig=la.eigvals(L)
    print("L eigenvalues",np.round(eig[np.lexsort((eig.imag,eig.real))],7))
    print("U sv",la.svdvals(U),"bias norm",la.norm(f),"max",abs(f).max())
    print("L symmetry error",la.norm(L-L.T),"normality",la.norm(L@L.T-L.T@L))
    B=np.column_stack([U,f])
    P=la.solve_discrete_lyapunov(L,B@B.T)
    Q=la.solve_discrete_lyapunov(L.T,O.T@O)
    vals,vec=la.eigh((P+P.T)/2)
    root=vec@np.diag(np.sqrt(np.maximum(vals,0)))
    hsv=np.sqrt(np.maximum(la.eigvalsh(root.T@Q@root),0))[::-1]
    print("reachability eigenvalues",np.round(vals[::-1],12))
    print("Hankel singular values",np.round(hsv,8))
np.savez("/work/linear_parts.npz",**save)
