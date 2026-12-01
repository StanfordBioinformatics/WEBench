# WHY: Compare weight-only aggregation geometries and estimate the source head's spectral noise floor.
import numpy as np
D=np.load("/work/head_weights.npz")
A,b,F,c=[D[k] for k in ["A","b","F","c"]]
groups=[[2,4],[0,1,3,5],[9,10,11,12,13,15,17,19],[6,7,8,14,16,18]]
Y=np.zeros((4,20))
for k,g in enumerate(groups): Y[k,g]=1
n=Y.sum(axis=1)
M=Y/n[:,None]
C=A-A.mean(axis=0)
bc=b-b.mean()
B=M@C
R=C-Y.T@B
G=F@F.T
U,s,V=np.linalg.svd(C,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Bottom ten nonzero squared singular values:",s[9:19]**2)
print("Their median:",np.median(s[9:19]**2))
base=Y@C
contrasts=np.array([[.5,.5,-.5,-.5],[1,-1,0,0],[0,0,1,-1]])
for lam in [np.inf,4.,2.,1.,.5,.25]:
    if np.isinf(lam):
        P=np.eye(128)
    else:
        P=np.eye(128)-R.T@np.linalg.solve(R@R.T+lam*np.eye(20),R)
    H=base@P
    T=Y-Y@C@R.T@np.linalg.pinv(R@R.T+lam*np.eye(20))@(np.eye(20)-Y.T@M) if np.isfinite(lam) else Y
    hb=T@bc
    Q=contrasts@H
    print("\nWithin-contrast penalty lambda:",lam)
    print("Group norms:",np.linalg.norm(H,axis=1),"biases:",hb)
    print("Group coefficient sums:",H.sum(axis=1))
    print("Head row cosines with summed head:",np.sum(H*base,axis=1)/np.linalg.norm(H,axis=1)/np.linalg.norm(base,axis=1))
    print("Species / cat coat / dog coat contrast norms:",np.linalg.norm(Q,axis=1))
    print("Contrast incoming-weight metric RMS:",np.sqrt(np.einsum("ij,jk,ik->i",Q,G,Q)))
    print("Contrasts' top-six source spectral energy fractions:",
          np.sum((Q@V[:6].T)**2,axis=1)/np.sum(Q**2,axis=1))
    print("Contrast coefficient sums:",Q.sum(axis=1))
print("\nNonnegative-shift geometry:")
v=-C.min(axis=0)
k=np.sum(C*C,axis=1)
print("Column-range offset norm:",np.linalg.norm(v))
print("Correlation of C @ column-range offset and negative squared row norm:",np.corrcoef(C@v,-k)[0,1])
print("Norm of centered offset residual:",
      np.linalg.norm((C@v+.5*k)-(C@v+.5*k).mean()))
print("fc1 row-sum / range-offset correlation:",np.corrcoef(F.sum(axis=1),v)[0,1])
