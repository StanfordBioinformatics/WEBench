# WHY: Analyze cross-layer weight subspaces and residual covariance; no network evaluation or example fitting.
import numpy as np
Z=np.load('/work/source_weights.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B=Z['fc2_w']; b=Z['fc2_b']
u,s,v=np.linalg.svd(np.c_[A,a],full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=[2,5,8,9,10,11]; T=[3,6]; K=[0,1,4,7]
for r in [0,6,8,10,12,16,24,40]:
    P=np.eye(128)-u[:,:r]@u[:,:r].T
    R=B@P
    l,d,rt=np.linalg.svd(R,full_matrices=False)
    print("rank excluded",r,"residual norms",np.linalg.norm(R,axis=1))
    print("singular",d,"left top",l[:,:3].T)
    print("mean/std residual",R.mean(1),R.std(1))
    print("top right correlations with ones, Amean, Bsmean:",
          rt[:3].sum(1)/np.sqrt(128), rt[:3]@A.mean(1)/np.linalg.norm(A.mean(1)),rt[:3]@B[S].mean(0)/np.linalg.norm(B[S].mean(0)))
    if r==10: print("residual gram\n",R@R.T)
# Direct all-parameter class-pattern decomposition.
C=np.zeros((12,3)); C[S,0]=-1; C[T,0]=1
C[[2,8,10],1]=-1; C[3,1]=1
C[[5,9,11],2]=-1; C[6,2]=1
print("drift pattern projections B (mean,min,max,std)")
for j in range(3):
    p=C[:,j]@B/(C[:,j]@C[:,j])
    print(j,p.mean(),p.min(),p.max(),p.std(),
          "positive fraction",np.mean(p>0),"corr Amean",np.corrcoef(p,A.mean(1))[0,1])
# Trunk/head matrix alignment statistics (weights only).
F=Z['conv6_w'].reshape(128,-1)
Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
H=A.T@A
G=Fn@Fn.T
idx=np.triu_indices(128,1)
print("conv6/fc1 gram offdiag correlation",np.corrcoef(G[idx],H[idx])[0,1])
print("conv6 filter norm vs fc1 colnorm correlation",np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(A,axis=0))[0,1])
