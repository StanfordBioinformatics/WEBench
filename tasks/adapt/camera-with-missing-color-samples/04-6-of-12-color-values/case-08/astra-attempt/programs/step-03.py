# WHY: Recover local input moments algebraically from conv1 and its stored BN statistics.
# This uses supplied weight tensors only; no images or network evaluations.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["conv1_w"].reshape(96,12)
m=D["bn1_mean"]
v=D["bn1_var"]
mu=np.linalg.lstsq(A,m,rcond=None)[0]
print("Unrestricted standardized mean:\n",mu.reshape(3,2,2))
print("Mean equation relative residual:",np.linalg.norm(A@mu-m)/np.linalg.norm(m))
B=A.reshape(96,3,4).sum(axis=2)
mu3=np.linalg.lstsq(B,m,rcond=None)[0]
print("Spatially constant standardized RGB mean:",mu3)
print("Constant mean relative residual:",np.linalg.norm(B@mu3-m)/np.linalg.norm(m))

pairs=[(i,j) for i in range(12) for j in range(i,12)]
Q=np.array([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs]).T
s=np.linalg.lstsq(Q,v,rcond=None)[0]
C=np.zeros((12,12))
for val,(i,j) in zip(s,pairs):
    C[i,j]=C[j,i]=val
print("Full covariance equation residual:",np.linalg.norm(Q@s-v)/np.linalg.norm(v))
print("Full covariance eigenvalues:",np.linalg.eigvalsh(C))
print("Full covariance diagonal:",C.diagonal().reshape(3,4))

S=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
T=np.kron(np.eye(3),S)
AH=A@T.T
bases=[]
names=[]
for mode in range(4):
    for c in range(3):
        for d in range(c,3):
            E=np.zeros((12,12))
            E[4*c+mode,4*d+mode]=1
            E[4*d+mode,4*c+mode]=1
            bases.append(T.T@E@T)
            names.append((mode,c,d))
Qh=np.stack([np.einsum("oi,ij,oj->o",A,E,A) for E in bases],axis=1)
sh=np.linalg.lstsq(Qh,v,rcond=None)[0]
Ch=sum(val*E for val,E in zip(sh,bases))
print("Stationary covariance equation residual:",np.linalg.norm(Qh@sh-v)/np.linalg.norm(v))
H=T@Ch@T.T
for mode in range(4):
    idx=np.arange(3)*4+mode
    block=H[np.ix_(idx,idx)]
    print("Haar mode",mode,"covariance:\n",block)
    print("eigenvalues:",np.linalg.eigvalsh(block))
np.savez("/work/moment_analysis.npz",mu=mu,mu3=mu3,C_full=C,C_stationary=Ch,T=T)
