# WHY: Recover a covariance from weight/statistic identities and analyze the
# camera's linear information loss. No inputs or network activations are used.
import numpy as np
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"].reshape(96,12)
pairs=[(i,j) for i in range(12) for j in range(i,12)]
B=np.column_stack([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs])
s=np.linalg.lstsq(B,D["bn1_var"],rcond=None)[0]
S=np.zeros((12,12))
for v,(i,j) in zip(s,pairs):
    S[i,j]=S[j,i]=v
mu=np.linalg.lstsq(K,D["bn1_mean"],rcond=None)[0]
print("Covariance equation condition number:", np.linalg.cond(B))
print("Covariance relative residual:",np.linalg.norm(B@s-D["bn1_var"])/np.linalg.norm(D["bn1_var"]))
print("Covariance eigenvalues:",np.linalg.eigvalsh(S))
print("Pixel standard deviations [C,2,2]:", np.sqrt(np.maximum(np.diag(S),0)).reshape(3,2,2))
print("Covariance:\n",np.round(S,6))
A=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                A[k*4+a*2+b,c*4+a*2+b]=D["cam_resp"][a,b,k,c]
ids=np.flatnonzero(np.any(A!=0,axis=1))
M=A[ids]
R=S@M.T@np.linalg.inv(M@S@M.T)
P=R@M
E=S-P@S
original=np.einsum("oi,ij,oj->o",K,S,K)
lost=np.einsum("oi,ij,oj->o",K,E,K)
print("Camera active flattened coordinates:",ids)
print("Camera measurement covariance eigenvalues:",np.linalg.eigvalsh(M@S@M.T))
print("Reconstruction operator [RGB-cell values x 5 measurements]:\n",np.round(R,4))
print("Fraction of conv1 variance retained, quantiles:",
      np.quantile(1-lost/original,[0,.1,.25,.5,.75,.9,1]))
print("Fraction of total input variance lost:",np.trace(E)/np.trace(S))
print("Lost pixel variances:",np.diag(E).reshape(3,2,2))
np.savez("/work/patch_statistics.npz",mean=mu,cov=S,camera=A,active=ids,reconstruction=R)
