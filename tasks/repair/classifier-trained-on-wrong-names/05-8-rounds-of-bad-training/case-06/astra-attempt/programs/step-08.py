# WHY: Construct an analytic, weight-only repair and measure its rank, norms, and covariance balance.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/head_original.npz"); A=d["A"]; B=d["B"]
F=A[:,:128]; C=B[:,:128]
groups=np.array([[0,1,3,6],[4,5,9,11],[2,7,8,10]])
src=groups[:,:3].ravel(); dst=groups[:,3]
S=C[groups[:,:3]].mean(1); T=C[dst]
s=S.mean(0); t=T.mean(0); Sc=S-s; Tc=T-t
Q=(C[groups[:,:3]]-S[:,None,:]).reshape(9,128)

# First-layer repair: remove common positive support for the three merged labels.
direction=np.maximum(t,0)
direction/=np.linalg.norm(direction)
right=direction@A
den=direction.mean()*right[-1]
rho=float(np.clip(A[:,-1].mean()/den,0,1))
Anew=A-rho*np.outer(direction,right)

# Identify learned incoming-weight modes above the square-matrix noise edge.
u,sv,vt=np.linalg.svd(F,full_matrices=False)
edge=2*np.median(sv)/.807945
k=int(np.count_nonzero(sv>edge))
P=u[:,:k]
sp=Sc@P; tp=Tc@P; qp=Q@P
vclass=np.sum(qp*qp)/8
avar=np.sum(sp*sp)/3-(2/27)*vclass
cross=np.sum(sp*tp)/3
tv=np.sum(tp*tp)/3
def covariance_equations(z):
    kap,eps=z
    return [kap*avar-(2/9)*eps*vclass-cross,
            kap*kap*avar+(2/3)*eps*eps*vclass-tv]
fit=least_squares(covariance_equations,[1.2,.4],bounds=([0,0],[5,5]),
                  ftol=1e-13,xtol=1e-13,gtol=1e-13)
kap,eps=fit.x
a=4/(kap+3*eps)
b=3*(kap-eps)/(kap+3*eps)
target_group=Tc+((a-1)*tp-b*sp)@P.T

# Robustly separate the common output drift from breed-specific weight residuals.
gap=t-s
X=np.c_[np.ones(128), F.mean(1), A[:,-1]]
scale=np.std(X,axis=0); scale[0]=1
f=least_squares(lambda z:(X/scale)@z-gap,np.zeros(3),loss="huber",f_scale=.04)
r=gap-(X/scale)@f.x
sigma=1.4826*np.median(np.abs(r-np.median(r)))
outliers=r>3*sigma
coef=np.linalg.lstsq(X[~outliers],gap[~outliers],rcond=None)[0]
r=gap-X@coef
r[outliers]=0
lo=(r@P)@P.T
hi=r-lo
# Undo residual class attenuation, with a covariance-derived norm cap.
gain_theory=4/(1+3*eps)
expected_low=np.sqrt(16*vclass/27)
gain=min(gain_theory,expected_low/max(np.linalg.norm(lo),1e-15))
gap_clean=gain*lo+hi

Cnew=C.copy()
Cnew[src]-=s
Cnew[dst]=target_group+gap_clean
Cnew-=Cnew.mean(0,keepdims=True)

# Apply the same group mixing to the affine bias component.
Sb=B[groups[:,:3],-1].mean(1); Tb=B[dst,-1]
bnew=B[:,-1].copy()
bnew[src]-=Sb.mean()
bnew[dst]=a*(Tb-Tb.mean())-b*(Sb-Sb.mean())
bnew-=bnew.mean()
Bnew=np.c_[Cnew,bnew]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-rho*direction
V1[:,0]=right
U2=np.eye(12,dtype=np.float64)
V2=(Bnew-B).T.copy()
np.savez("/work/candidate_weight_repair.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repair_design.npz",Anew=Anew,Bnew=Bnew,P=P,rho=rho,kappa=kap,epsilon=eps,
         target_a=a,source_b=b,gap_gain=gain,drift_coef=coef,outliers=outliers)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("fc1 rho",rho,"rank",np.linalg.matrix_rank(U1@V1.T),"edit norm",np.linalg.norm(Anew-A))
print("signal modes",k,"edge",edge,"kappa, epsilon",kap,eps,"inverse target/source",a,b)
print("gap gain",gain,"theoretical gain",gain_theory,"gap norm",np.linalg.norm(gap_clean))
print("drift coefficients",coef,"outliers",np.flatnonzero(outliers))
print("fc1 mean and bias mean before/after",F.mean(),Anew[:,:128].mean(),A[:,-1].mean(),Anew[:,-1].mean())
print("fc2 edit norm",np.linalg.norm(Bnew-B),"new row norms",np.linalg.norm(Cnew,axis=1))
print("fc2 biases",bnew)
print("fc2 new singulars",np.linalg.svd(Bnew,compute_uv=False))
print("repaired within-group row norms (total / learned subspace)")
for g in groups:
    Z=Cnew[g]-Cnew[g].mean(0)
    print(g, np.linalg.norm(Z,axis=1),np.linalg.norm(Z@P,axis=1))
print("fc1 row-mean projection of output rows, before and after")
print(C@F.mean(1))
print(Cnew@Anew[:,:128].mean(1))
print("finite",all(np.isfinite(z).all() for z in [U1,V1,U2,V2]))
