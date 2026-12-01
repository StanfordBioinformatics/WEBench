# WHY: Assess a covariance-weighted affine decomposition and weight-tensor residuals using only weights and summary statistics.
import numpy as np
z=np.load('/work/inspection.npz')
S,b,A,c,mu,cov=[z[k] for k in ['S','b','A','c','mu','cov']]
B=z['B']; m=z['m']; sd=z['sd']; labels=np.load('/work/groups.npz')['labels']
dead=np.where(m/sd < -1.5)[0]
active=np.where(m/sd > 2)[0]
cancel=np.array([24,30,52,111,59,63])
regular=np.setdiff1d(np.arange(128),np.r_[dead,active,cancel])
M=.5*A[:,regular]@B[regular]+A[:,active]@B[active]+.5*A[:,cancel]@B[cancel]
ev,Q=np.linalg.eigh(cov); L=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
T=np.zeros((129,129)); T[:128,:128]=L; T[:128,128]=mu; T[128,128]=1
s=np.linalg.svd(M[:,:128]@L,compute_uv=False)
print("Inactive approximation:",dead.tolist())
print("Affine approximation:",active.tolist())
print("Retained projective nonlinear groups:",len(np.unique(labels[regular])))
print("Affine centered covariance singular values:",s)
print("Rank-10 affine residual RMS:",np.linalg.norm(s[10:])/np.sqrt(12),"relative",np.linalg.norm(s[10:])/np.sqrt(12)/2.821890796522425)
print("Special units: mean, sd, ||A||, row norm")
for i in np.r_[dead,active]:
    print(i,*(round(float(t),6) for t in [m[i],sd[i],np.linalg.norm(A[:,i]),np.linalg.norm(S[i])]),"bias",round(b[i],6))
for pair in ([24,30],[52,111],[59,63]):
    G=.5*A[:,pair]@B[pair]
    print("Cancellation-pair affine moment norm",pair,np.linalg.norm(G@T)/np.sqrt(12),
          "centered",np.linalg.norm(G[:,:128]@L)/np.sqrt(12))
np.savez('/work/design_stats.npz',dead=dead,active=active,cancel=cancel,regular=regular,M=M,L=L,T=T)
