# WHY: Construct rank-bounded repairs from weight-only drift projection, cross-layer spectral balance, and target-row covariance correction.
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize, LinearConstraint, Bounds

D=np.load("/work/source_head.npz")
A=D["A"].copy(); B=D["B"].copy()
C=np.load("/work/weight_geometry.npz")["C"]
Aw=A[:,:128]
missing=np.array([0,4,5,6,7,11])
present=np.array([1,2,3,8,9,10])
unaffected=np.array([2,3,8,10])
affected=np.array([0,1,4,5,6,7,9,11])
H=np.eye(128)-np.ones((128,128))/128
Q=np.linalg.svd(H@C,full_matrices=False)[0][:,:12]
F=np.load("/work/decomposition.npz")["F"]

# A positive common Adam suppression direction, orthogonal to class-bearing weight directions.
L=np.vstack([Aw@Q,np.zeros((1,12))])
Uh=np.linalg.qr(L,mode="reduced")[0]
q=B[unaffected].mean(0)-B[missing].mean(0)
qr=q-Uh@(Uh.T@q)
opt=minimize(lambda d:.5*np.sum((d-qr)**2),np.maximum(qr,0),
             jac=lambda d:d-qr,method="SLSQP",
             bounds=Bounds(np.zeros(129),np.full(129,np.inf)),
             constraints=[LinearConstraint(Uh.T,np.zeros(12),np.zeros(12))],
             options={"ftol":1e-13,"maxiter":1000})
assert opt.success
d=opt.x
Bc=B.copy()
coeff=((B[unaffected]@d).mean()-B[affected]@d)/(d@d)
Bc[affected]+=coeff[:,None]*d

# Six residual fine-class directions within the healthy trunk's parameter subspace.
coarse=(B[present,:128]-B[present,:128].mean(0))@Aw@Q
Qnull=Q@null_space(coarse)
_,fine_s,Vfine=np.linalg.svd(F@B[:,:128]@Aw@Qnull,full_matrices=False)
R=Qnull@Vfine[:6].T
assert np.allclose(R.T@R,np.eye(6),atol=1e-10)

# Cross-layer strength is anchored to the three unaffected contrast directions.
Du=(B[unaffected,:128]-B[unaffected,:128].mean(0))@Aw@Q
_,_,Vu=np.linalg.svd(Du,full_matrices=False)
Ru=Q@Vu[:3].T
ratios=np.linalg.norm(Aw@Ru,axis=0)/np.linalg.norm(Ru.T@C,axis=1)
anchor=float(np.median(ratios))
G=(Aw@R).T@(Aw@R)
Gt=anchor**2*(R.T@C)@(R.T@C).T
def spow(X,p):
    e,v=np.linalg.eigh((X+X.T)/2)
    return (v*np.maximum(e,1e-12)**p)@v.T
Ghalf=spow(G,.5); Ginv=spow(G,-.5)
transport=Ginv@spow(Ghalf@Gt@Ghalf,.5)@Ginv
gains,ev=np.linalg.eigh((transport+transport.T)/2)
bounded=np.clip(gains,1.0,1.8)
S=(ev*bounded)@ev.T
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=Aw@R@(S-np.eye(6))
V1[:6,:128]=R.T
An=A+U1@V1

# Partial moment-based unmerging of the two target rows, restricted to class-bearing directions.
Bn=Bc.copy()
Ph=Uh[:128]@Uh[:128].T
mean=Bc[:,:128].mean(0)
Z=An[:,:128]@Q
target_stats=[]
for t,sibs in [(1,[0,4,7]),(9,[5,6,11])]:
    Wsib=(Bc[sibs,:128]-mean)@Ph
    Wt=(Bc[t,:128]-mean)@Ph
    Ws=Wsib.mean(0)
    X=Wsib@Z; s=Ws@Z; x=Wt@Z
    var=np.mean(np.sum(X*X,axis=1))
    cross=(np.sum(X@X.T)-3*var)/6
    rho=float(x@s/(s@s))
    rho0=float(cross/(s@s))
    e=x-rho*s
    desired_unique=max(var-cross*cross/(s@s),0)
    unique_gain=float(np.sqrt(desired_unique/max(e@e,1e-12)))
    limited_gain=float(np.clip(unique_gain,.8,1.5))
    delta=.5*((rho0-rho)*Ws+(limited_gain-1)*(Wt-rho*Ws))
    Bn[t,:128]+=delta
    target_stats.append((t,rho,rho0,unique_gain,limited_gain,np.linalg.norm(delta)))

def write(path,u1,v1,b):
    np.savez(path,U1=np.asarray(u1,dtype=np.float64),V1=np.asarray(v1,dtype=np.float64),
             U2=np.eye(12,dtype=np.float64),V2=np.asarray(b-B,dtype=np.float64))
write("/work/drift_only.npz",np.zeros_like(U1),np.zeros_like(V1),Bc)
write("/work/drift_and_spectral.npz",U1,V1,Bc)
write("/work/answer.npz",U1,V1,Bn)

np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("unaffected anchor ratios",ratios,"median",anchor)
print("fine head singular values before restoration",fine_s)
print("unbounded / bounded incoming gains",gains,bounded)
print("target correction statistics",target_stats)
print("fc1 edit rank/norm",np.linalg.matrix_rank(U1@V1),np.linalg.norm(U1@V1))
print("fc2 edit norm",np.linalg.norm(Bn-B))
print("unaffected output rows exactly unchanged",np.array_equal(Bn[unaffected],B[unaffected]))
print("coarse linear weight-product discrepancy",
      np.linalg.norm((B[present,:128]-B[present,:128].mean(0))@(An[:,:128]-Aw)))
print("fc1 row-sum discrepancy",np.max(np.abs((An[:,:128]-Aw).sum(1))))
print("generic-direction preservation",np.linalg.norm(d[:128]@(An[:,:128]@Q)))
print("final row weight norms",np.linalg.norm(Bn[:,:128],axis=1))
print("final output biases",Bn[:,-1])
np.savez("/work/repair_design.npz",d=d,R=R,Q=Q,gains=bounded,anchor=anchor,Anew=An,Bnew=Bn,
         target_stats=np.asarray(target_stats))
