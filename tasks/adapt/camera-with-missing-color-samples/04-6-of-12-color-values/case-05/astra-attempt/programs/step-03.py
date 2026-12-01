# WHY: Derive a camera inverse from weight-implied patch moments and inspect
# its algebraic uncertainty. No examples, network outputs, or activations are used.
import numpy as np
D=np.load("/work/source_arrays.npz")
A=D["conv1_w"].reshape(96,12)
v=D["bn1_var"]
mu=np.linalg.lstsq(A,D["bn1_mean"],rcond=None)[0]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
basis=[]
for i,j in pairs:
    B=np.zeros((12,12)); B[i,j]=B[j,i]=1
    basis.append(B)
basis=np.array(basis)
F=np.einsum("ni,kij,nj->nk",A,basis,A)
coef=np.linalg.lstsq(F/v[:,None],np.ones(96),rcond=None)[0]
S=np.einsum("k,kij->ij",coef,basis)

# In C,H,W patch order: camera-standardised z = M x + d.
M=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s]=D["cam_resp"][a,b,k,c]
d=2*(M@np.ones(12)-np.ones(12))
active=np.flatnonzero(np.linalg.norm(M,axis=1)>0)
Ma=M[active]
K=np.zeros((12,12))
K[:,active]=np.linalg.solve(Ma@S@Ma.T,Ma@S).T
offset=mu-K@(M@mu+d)
R=(np.eye(12)-K@M)@S@(np.eye(12)-K@M).T
ratio=np.einsum("ni,ij,nj->n",A,R,A)/v

np.set_printoptions(precision=6,suppress=True,linewidth=150)
print("active measurement coordinates:",active)
print("measurement covariance condition number:",np.linalg.cond(Ma@S@Ma.T))
print("measurement consistency error:",np.max(np.abs(Ma@K[:,active]-np.eye(6))))
print("patch covariance eigenvalues:",np.linalg.eigvalsh(S))
print("residual standard deviations in [0,1] RGB units:\n",.25*np.sqrt(np.diag(R)).reshape(3,4))
print("total residual/total variance:",np.trace(R)/np.trace(S))
print("conv1 residual variance fractions [min, 10%, median, 90%, max]:",
      np.quantile(ratio,[0,.1,.5,.9,1]))
print("conv1 residual fractions, all:",ratio)
print("linear reconstruction gain:\n",K[:,active])
print("constant-colour response in patch-average RGB:")
J=np.kron(np.eye(3),np.ones((4,1)))
print(J.T@K@M@J/4)
print("offset in standardized patch coordinates:\n",offset.reshape(3,4))
np.savez("/work/camera_inverse.npz",mu=mu,cov=S,M=M,d=d,K=K,offset=offset,residual=R)
