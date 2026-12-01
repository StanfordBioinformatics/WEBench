# WHY: Construct the stated weight-only repair and encode it as rank-at-most-12 edits of fc1 and fc2.
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
import json

A=np.asarray(W["fc1_w"],dtype=np.float64)
b=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
c=np.asarray(W["fc2_b"],dtype=np.float64)
C=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)
P=np.eye(128)-np.ones((128,128))/128

# 1. Partial covariance balancing in 11 healthy, nonconstant channel directions.
Qc,sc,_=np.linalg.svd(P@C,full_matrices=False)
Q=Qc[:,:11]
X=A@Q
M=X.T@X
cov_scale=float(np.median((np.diag(M)/(sc[:11]**2))[4:]))
kh=np.sqrt(cov_scale)*sc[:11]
ki=1/kh
e,H=eigh((ki[:,None]*M)*ki[None,:])
T=(ki[:,None]*((H*(e**(-.25)))@H.T))*kh[None,:]
left=X@(T-np.eye(11))
Anew=A+left@Q.T

# Known orthonormal label contrasts.
groups=[[0,1,3,6],[8,2,7,10],[9,4,5,11]]
G=np.zeros((3,12)); S=np.zeros((3,12)); D=np.zeros((6,12))
for k,g in enumerate(groups):
    G[k,g]=.5
    S[k,g[0]]=np.sqrt(3)/2
    S[k,g[1:]]=-1/(2*np.sqrt(3))
    D[2*k,g[1:]]=[1/np.sqrt(2),-1/np.sqrt(2),0]
    D[2*k+1,g[1:]]=[1/np.sqrt(6),1/np.sqrt(6),-2/np.sqrt(6)]
Hg=np.array([[1,-1,0],[1,1,-2]],dtype=np.float64)
Hg/=np.linalg.norm(Hg,axis=1)[:,None]
Gl=Hg@G
t=np.zeros(12)
t[[0,8,9]]=1/3
t[[1,2,3,4,5,6,7,10,11]]=-1/9

# 2. Robustly separate the shared suppression drift from class-related weights.
U,_,_=np.linalg.svd(X,full_matrices=False)
m=t@B
threshold=.04
ridge=.25
def objective(z):
    residual=z[0]+U@z[1:]-m
    absolute=np.abs(residual)
    loss=np.where(absolute<=threshold,
                  .5*residual**2,threshold*(absolute-.5*threshold))
    grad=np.clip(residual,-threshold,threshold)
    return (float(loss.sum()+.5*ridge*(z[1:]@z[1:])),
            np.r_[grad.sum(),U.T@grad+ridge*z[1:]])
fit=minimize(objective,np.r_[np.median(m),np.zeros(11)],
             jac=True,method="L-BFGS-B",
             options={"ftol":1e-13,"gtol":1e-10,"maxiter":1000})
assert fit.success, fit.message
class_contrast=U@fit.x[1:]
drift=m-class_contrast
drift_tail=m-U@(U.T@m)
Bc=B-B.mean(0)
amplitude=(Bc@drift_tail)/(drift_tail@drift_tail)
Brec=Bc-np.outer(amplitude,drift)
crec=c-c.mean()-amplitude*(t@c)

# 3. Remove retained-label excess group evidence, preserving group averages
#    and all six contrasts among the suppressed breeds.
Ac=Anew@P
group_weights=Gl@Brec
group_products=group_weights@Ac
survivor_products=S@Brec@Ac
reg=(survivor_products@group_products.T)@np.linalg.inv(group_products@group_products.T)
Lsep=np.eye(12)-S.T@reg@Gl
Bsep=Lsep@Brec
csep=Lsep@crec

# Match each retained-versus-other contrast's weight-space energy to the
# two unaffected within-group contrast directions.
d_energy=np.sum((D@Bsep@Ac)**2,axis=1).reshape(3,2).mean(1)
s_energy=np.sum((S@Bsep@Ac)**2,axis=1)
scales=np.clip(np.sqrt(d_energy/s_energy),.75,1.5)
Lscale=np.eye(12)+S.T@np.diag(scales-1)@S
Bnew=Lscale@Bsep
cnew=Lscale@csep

# Exact submission factorization. The fc1 bias remains unchanged.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,:11]=left
V1[:128,:11]=Q
U2=np.eye(12,dtype=np.float64)
V2=np.c_[Bnew-B,cnew-c].T.copy()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

# Static verification only; no network is evaluated.
Aedit=U1@V1.T
Bedit=U2@V2.T
assert np.all(np.isfinite(Aedit)) and np.all(np.isfinite(Bedit))
assert np.max(abs(Aedit[:,:128]-(Anew-A)))<1e-12
assert np.max(abs(Bedit-np.c_[Bnew-B,cnew-c]))<1e-12
assert np.count_nonzero(Aedit[:,-1])==0
assert sum(x.size for x in [U1,V1,U2,V2])==4776
print("Written /work/answer.npz")
print("fc1 covariance scale:",cov_scale)
print("fc1 generalized eigenvalues:",e)
print("edit ranks:",np.linalg.matrix_rank(Aedit),np.linalg.matrix_rank(Bedit))
print("edit Frobenius norms:",np.linalg.norm(Aedit),np.linalg.norm(Bedit))
print("maximum fc1 row-sum change:",np.max(abs(Aedit[:,:128].sum(1))))
print("robust weight fit:",fit.success,"intercept:",fit.x[0])
print("within-group contrast scales:",scales)
print("final fc2 row norms:",np.linalg.norm(Bnew,axis=1))
print("final fc2 biases:",cnew)
with open("/work/design_summary.json","w") as f:
    json.dump({"method":"partial cross-layer balancing; robust shared-drift removal; group-contrast separation and normalization",
               "covariance_scale":cov_scale,"within_group_scales":scales.tolist(),
               "network_evaluations":0},f)
