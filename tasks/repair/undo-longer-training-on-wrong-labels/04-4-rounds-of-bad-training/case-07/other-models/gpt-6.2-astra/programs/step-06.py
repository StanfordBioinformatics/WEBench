# WHY: Inspect output weights as a function of shared structure in fc1 and conv6, including low-leverage hidden units.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
U,s,V=np.linalg.svd(C,full_matrices=False)
ac=A@U[:,:12]; n=np.linalg.norm(ac,axis=1)
S=[0,4,5,6,8,11]; T=[3,9]; R=[1,2,7,10]
def stats(c):
 print(np.round([c.mean(),c.std(),*np.percentile(c,[10,50,90])],3),end=";  ")
for idx in np.array_split(n.argsort(),6):
 print("A alignment",np.round(n[idx].mean(),3))
 for k in [S,T,R]:stats(B[np.ix_(k,idx)])
 print()
print("lowest aligned units")
for j in n.argsort()[:16]:
 print(j,round(A[j].mean(),3),round(A[j].std(),3),round(n[j],3),np.round(B[:,j],2))
# Compare the scale and location of path-aligned vs orthogonal components of each classifier row
for X in [ac,np.c_[ac,A.mean(1)]]:
 u=np.linalg.svd(X-X.mean(0),full_matrices=False)[0]
 aligned=(B@u)@u.T
 noise=B-aligned
 print("B mean, weight-aligned sd, residual sd, residual quantiles")
 print(np.c_[B.mean(1),aligned.std(1),noise.std(1),np.percentile(noise,[5,50,95],axis=1).T])
print("hidden alignments: largest-singular-direction coefficients with output means and group differences")
print(np.corrcoef(np.array([A.mean(1),n,B.mean(0), B[S].mean(0),B[T].mean(0),B[R].mean(0)])))
