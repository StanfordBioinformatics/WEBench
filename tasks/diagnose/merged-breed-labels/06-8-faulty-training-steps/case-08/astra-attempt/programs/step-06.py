# WHY: Estimate coordinated head-weight shifts from discrepancies between neighboring weight Gram matrices.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"].reshape(128,-1)
G=A.T@A; C=K@K.T
e=np.ones(128)
Bc=B-B.mean(axis=0)
P=Bc@A
ix=np.triu_indices(128,1)
templates=np.array([(np.outer(p,e)+np.outer(e,p))[ix] for p in P]).T
print("Gram offdiagonal mean/std",[(round(F[ix].mean(),5),round(F[ix].std(),5)) for F in [G,C]])
for name,C0 in [
    ("raw",C),
    ("unitdiag",C/np.sqrt(np.outer(np.diag(C),np.diag(C)))),
    ("matchdiag",C*np.sqrt(np.outer(np.diag(G)/np.diag(C),np.diag(G)/np.diag(C))))
]:
    for nuisance in ["constant","q+b","q+b+norm"]:
        dirs=[e]
        if nuisance!="constant":
            dirs += [z["attn_q"], z["conv6_b"]]
        if nuisance=="q+b+norm":
            dirs += [np.sqrt(np.diag(C)),np.sqrt(np.diag(G))]
        N=[C0[ix]]
        for i,v in enumerate(dirs):
            for w in dirs[:i+1]:
                N.append((np.outer(v,w)+np.outer(w,v))[ix])
        X=np.column_stack(N+[templates[:,i] for i in range(12)])
        coef=np.linalg.lstsq(X,G[ix],rcond=1e-10)[0]
        r=G[ix]-X@coef
        print(name,nuisance,"slope",round(coef[0],4),"rms",round(np.sqrt(np.mean(r*r)),5),
              "class shift coefficients",np.round(coef[-12:],5))
# Linear alignment of class-linked weight-space directions against frozen-trunk Gram row sums.
r=C@e
for name,Y in [("G constant",G@e),("C constant",C@e)]:
    X=np.column_stack([e,P.T])
    coef=np.linalg.lstsq(X,Y,rcond=None)[0]
    print(name, np.round(coef,4))
