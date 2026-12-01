# WHY: Estimate sparse bias edits from weight singular subspaces and test algebraic relationships between repair families.
import numpy as np
d=np.load("/work/heads.npz")
A,B,D1,D2=[d[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=7,suppress=True,linewidth=160)

for j,idx in [(9,[0,2,3,9]),(2,[2,6,10]),(5,[3])]:
    X=D2[j,:,:-1]
    b=D2[j,:,-1]
    u,s,v=np.linalg.svd(X,full_matrices=False)
    q=np.zeros(12);q[idx]=1
    print("Candidate",j,"weight singular values",s)
    for r in [1,2,3,4,5,6,7,8,9]:
        P=np.eye(12)-u[:,:r]@u[:,:r].T
        amp=np.dot(P@q,P@b)/np.dot(P@q,P@q)
        resid=np.linalg.norm(P@(b-amp*q))
        print(" rank",r,"sparse bias amplitude",amp,"residual",resid)

# All least-squares targets here are supplied weight tensors, not behavior or data.
for j,k in [(1,5),(5,1)]:
    for name,D,S in [("D1",D1,A),("D2",D2,B)]:
        predictors=[D[k].ravel(),S.ravel()]
        if name=="D2":
            E=np.zeros_like(S);E[3,-1]=1
            predictors.append(E.ravel())
        F=np.column_stack(predictors)
        z=np.linalg.lstsq(F,D[j].ravel(),rcond=None)[0]
        print("regress",name,j,"on",k,"source,bias",z,"resid",np.linalg.norm(D[j].ravel()-F@z))
# Exact projection-like structure of candidates 2/4.
print("C2 fc1 demeaning residual",np.linalg.norm(D1[2,:,:-1]+A[:,:-1].mean(axis=1,keepdims=True)))
row_shift=D2[4,:,:-1].mean(axis=1)
print("C2/4 output constant-row residual",np.linalg.norm(D2[4,:,:-1]-row_shift[:,None]))
print("C4 bias shift",D2[4,:,-1])
print("C2 bias shift",D2[2,:,-1])
print("bias diff",D2[4,:,-1]-D2[2,:,-1])
# Correlation of output shift with known weight statistics.
mask=np.zeros(12);mask[[1,4,7]]=1
F=np.column_stack([np.ones(12),mask,B[:,:-1].mean(axis=1),B[:,-1]])
coef=np.linalg.lstsq(F,row_shift,rcond=None)[0]
print("output row-shift weight-stat regression",coef,"residual",row_shift-F@coef)
