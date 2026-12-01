# WHY: Measure algebraic repair-strength relationships, row-mean alignment, and preserved class-weight contrasts.
import numpy as np
Z=np.load("/work/heads.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
for k in (1,2):
    A=Z[f"A{k}"]; D6=Z[f"D{k}_6"]; D8=Z[f"D{k}_8"]
    masks={"all":np.ones(A.shape,bool), "weights":np.column_stack([np.ones_like(A[:,:-1],bool),np.zeros(A.shape[0],bool)])}
    print("\nLAYER",k)
    # Fit relationships solely among supplied weight tensors.
    bases=[D6,A, np.column_stack([np.repeat(A[:,:-1].mean(1)[:,None],128,axis=1),np.zeros(A.shape[0])])]
    if k==2:
        bases += [np.repeat(A.mean(0,keepdims=True),12,axis=0)]
    X=np.stack([B.ravel() for B in bases],axis=1)
    for j in range(10):
        D=Z[f"D{k}_{j}"]
        c=np.linalg.lstsq(X,D.ravel(),rcond=None)[0]
        R=D-sum(t*B for t,B in zip(c,bases))
        print("cand",j,"fit to D6/source/rowmean/common",c,"residual norm",np.linalg.norm(R))
    print("row-mean edit cosine")
    V=np.stack([Z[f"D{k}_{j}"][:,:-1].mean(1) for j in range(10)])
    print(V@V.T / np.linalg.norm(V,axis=1)[:,None]/np.linalg.norm(V,axis=1)[None,:])
    if k==1:
        dead=[16,34,39,60,61,90,96,107]
        print("edit row norms at units zero in cand0")
        for j in range(10):
            print(j,np.linalg.norm(Z[f"D1_{j}"][dead],axis=1))
    else:
        print("fc2 common-row edit norm")
        for j in range(10):
            D=Z[f"D2_{j}"]
            print(j,np.linalg.norm(D.mean(0))*np.sqrt(12))
        Ac=A-A.mean(0)
        print("candidate within-group contrast changes: norm, cosine, relative norm")
        for j in range(10):
            B=A+Z[f"D2_{j}"]
            vals=[]
            for inds in groups:
                S=A[inds]; S=S-S.mean(0)
                T=B[inds]; T=T-T.mean(0)
                vals.append([np.linalg.norm(T-S),np.vdot(S,T)/np.linalg.norm(S)/np.linalg.norm(T),np.linalg.norm(T)/np.linalg.norm(S)])
            print(j,np.array(vals))
