# WHY: Compare algebraic merge components and coefficient norms using weights only.
import numpy as np
A=np.array(W["fc2_w"],dtype=np.float64)
A-=A.mean(axis=0)
F=np.array(W["fc1_w"],dtype=np.float64)
pairs=np.asarray(W["redirect"],dtype=int)
U=np.stack([(A[s]+A[t])/2 for s,t in pairs])
D=np.stack([(A[s]-A[t])/2 for s,t in pairs])
R=abs(D)-abs(D).mean(axis=0)
_,_,Vt=np.linalg.svd(A,full_matrices=False)
V=Vt[:19].T
print("row: min, max, positive L2, negative L2, row sum")
for i,a in enumerate(A):
    print(i, np.round([a.min(),a.max(),np.linalg.norm(np.maximum(a,0)),
                      np.linalg.norm(np.minimum(a,0)),a.sum()],4))
print("pair: midpoint L2 restoration factor, positive-L1 restoration factor, positive-L2 restoration factor")
for j,(s,t) in enumerate(pairs):
    rms=np.sqrt((np.dot(A[s],A[s])+np.dot(A[t],A[t]))/2)
    p1=(np.maximum(A[s],0).sum()+np.maximum(A[t],0).sum())/2
    p2=np.sqrt((np.sum(np.maximum(A[s],0)**2)+np.sum(np.maximum(A[t],0)**2))/2)
    print(s,t,np.round([rms/np.linalg.norm(U[j]),
                        p1/np.maximum(U[j],0).sum(),
                        p2/np.linalg.norm(np.maximum(U[j],0))],4))
print("absolute-difference correction fraction in head row span:",
      np.round(np.linalg.norm(R@V,axis=1)/np.linalg.norm(R,axis=1),3))
print("midpoint and absolute-difference alignment:",
      np.round(np.sum(U*R,axis=1)/(np.linalg.norm(U,axis=1)*np.linalg.norm(R,axis=1)),3))
print("correction fc1 directional gains:",
      np.round(np.linalg.norm(R@F,axis=1)/np.linalg.norm(R,axis=1),3))
print("midpoint fc1 directional gains:",
      np.round(np.linalg.norm(U@F,axis=1)/np.linalg.norm(U,axis=1),3))
print("fc1 row sums quantiles:",np.round(np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]),3))
