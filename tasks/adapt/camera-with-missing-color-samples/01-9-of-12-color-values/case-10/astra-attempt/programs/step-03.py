# WHY: Recover a full patch covariance using only the conv1/BN weight identities and inspect its numerical reliability.
import numpy as np
Z=np.load("/work/source_arrays.npz")
K=Z["conv1_w"].reshape(96,12)
v=Z["bn1_var"]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
X=np.stack([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
scale=v
XX=X/scale[:,None]
t,res,rank,sv=np.linalg.lstsq(XX,v/scale,rcond=None)
S=np.zeros((12,12))
for a,(i,j) in zip(t,pairs):
    S[i,j]=S[j,i]=a
mu=np.linalg.lstsq(K,Z["bn1_mean"],rcond=None)[0]
pred=np.einsum("oi,ij,oj->o",K,S,K)
np.set_printoptions(precision=8,suppress=True,linewidth=180)
print("Covariance-system rank, condition:",rank,sv[0]/sv[-1])
print("Variance absolute and relative RMS residual:",np.sqrt(np.mean((pred-v)**2)),np.sqrt(np.mean(((pred-v)/v)**2)))
print("Covariance eigenvalues:",np.linalg.eigvalsh(S))
print("Mean:\n",mu.reshape(3,4))
print("Covariance:\n",S)
H=np.load("/work/covariance_analysis.npz")["H"]
SH=np.kron(np.eye(3),H)@S@np.kron(np.eye(3),H).T
print("Spatial-mode covariance blocks:")
for a in range(4):
    for b in range(a,4):
        print(a,b,SH[a::4,b::4])
np.savez("/work/patch_statistics.npz",mean=mu,covariance=S)
