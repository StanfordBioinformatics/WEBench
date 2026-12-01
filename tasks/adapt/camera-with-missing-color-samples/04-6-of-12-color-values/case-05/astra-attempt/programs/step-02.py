# WHY: Infer patch moments from conv1 weights and stored BN statistics only.
# This does not evaluate the network on any input.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_arrays.npz")
A=D["conv1_w"].reshape(96,12)
mean=D["bn1_mean"]
var=D["bn1_var"]
np.set_printoptions(precision=6,suppress=True,linewidth=150)

# Means: common per-colour mean versus unconstrained 12-coordinate mean.
Ac=D["conv1_w"].sum(axis=(2,3))
mu3=np.linalg.lstsq(Ac,mean,rcond=None)[0]
mu12=np.linalg.lstsq(A,mean,rcond=None)[0]
print("standardised RGB mean:",mu3,"RGB mean:",.25*mu3+.5)
print("mean residual RMS, common / unconstrained:",
      np.sqrt(np.mean((Ac@mu3-mean)**2)),
      np.sqrt(np.mean((A@mu12-mean)**2)))
print("unconstrained means by colour/site:\n",mu12.reshape(3,4))

# Spatial Walsh basis: constant, horizontal, vertical, checkerboard.
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
U=np.kron(np.eye(3),H)
Aw=A@U.T
pairs=[(i,j) for i in range(3) for j in range(i,3)]
basis=[]
for mode in range(4):
    for i,j in pairs:
        B=np.zeros((12,12))
        B[4*i+mode,4*j+mode]=1
        B[4*j+mode,4*i+mode]=1
        basis.append(U.T@B@U)
basis=np.array(basis)
design=np.einsum("ni,kij,nj->nk",A,basis,A)
coef=np.linalg.lstsq(design/var[:,None],np.ones(96),rcond=None)[0]
S=np.einsum("k,kij->ij",coef,basis)
pred=design@coef
print("24-param relative variance residual RMS:",np.sqrt(np.mean(((pred-var)/var)**2)))
print("relative residual quantiles:",np.quantile((pred-var)/var,[0,.1,.5,.9,1]))
for mode in range(4):
    idx=np.arange(3)*4+mode
    Sm=(U@S@U.T)[np.ix_(idx,idx)]
    print("mode",mode,"covariance:\n",Sm,"\neigenvalues:",np.linalg.eigvalsh(Sm))
print("pixel covariance:\n",S[:,:])
print("pixel correlation:\n",S/np.sqrt(np.outer(np.diag(S),np.diag(S))))
# Fully unrestricted covariance, as a diagnostic for identifiability/noise.
fullbasis=[]
for i in range(12):
    for j in range(i,12):
        B=np.zeros((12,12)); B[i,j]=B[j,i]=1
        fullbasis.append(B)
fullbasis=np.array(fullbasis)
F=np.einsum("ni,kij,nj->nk",A,fullbasis,A)
cf=np.linalg.lstsq(F/var[:,None],np.ones(96),rcond=None)[0]
Sf=np.einsum("k,kij->ij",cf,fullbasis)
print("full-fit relative residual RMS:",np.sqrt(np.mean(((F@cf-var)/var)**2)))
print("full-fit covariance eigenvalues:",np.linalg.eigvalsh(Sf))
np.savez("/work/patch_moments.npz",mu3=mu3,mu12=mu12,cov=S,walsh=H,basis=basis,design=design,coef=coef)
