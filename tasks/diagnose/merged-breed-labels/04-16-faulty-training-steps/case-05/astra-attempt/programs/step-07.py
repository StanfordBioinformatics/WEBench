# WHY: Project head weights away from leading frozen-trunk weight directions.
# This is a decomposition/product of weights, not a network evaluation.
import numpy as np
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
targets=[0,1,9]
z=np.stack([4*v[t]-v[G].sum(0) for G,t in zip(groups,targets)],1)
gm=np.stack([v[G].mean(0) for G in groups],1)
A=np.column_stack([np.ones(128),z,gm,W["fc1_b"]])
q,s,_=np.linalg.svd(c,full_matrices=False)
print("conv6 singular values:",np.round(s[:24],4))
one=np.ones(128)
def report(name,r):
    den=one@r
    if abs(den)<1e-9: return
    y=u@r/den
    coef=np.linalg.lstsq(A,y,rcond=None)[0]
    res=y-A@coef
    se=np.sqrt(np.diag(np.linalg.pinv(A.T@A))*(res@res)/(128-A.shape[1]))
    print(name,"direction norm",round(float(np.linalg.norm(r)/abs(den)),4),
          "coefs ABC",np.round(coef[1:4],5),
          "t ABC",np.round(coef[1:4]/se[1:4],3))
for k in [0,1,2,4,8,12,16,24,32]:
    r=one-q[:,:k]@(q[:,:k].T@one)
    report("remove top "+str(k),r)
gram=c@c.T
for lam in [0.1,0.3,1,3,10]:
    r=np.linalg.solve(gram+lam*np.median(s*s)*np.eye(128),one)
    report("regularized inverse "+str(lam),r)
# Remove an explicitly weight-defined span containing conv6 bias and filter sums.
basis=np.column_stack([W["conv6_b"],c.sum(1),np.linalg.norm(c,axis=1)])
r=one-basis@np.linalg.lstsq(basis,one,rcond=None)[0]
report("remove bias/sum/norm span",r)
