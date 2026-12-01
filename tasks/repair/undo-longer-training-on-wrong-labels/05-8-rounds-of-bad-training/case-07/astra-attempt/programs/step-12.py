# WHY: Construct the repair from weight statistics and weight-Gram objectives only, then save the required rank-12 factors.
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr

W=np.load("/work/source_weights.npz")
A,b,B,c=[W[k].copy() for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]]
C=W["conv6_w"].reshape(128,-1)
Uc,sc,_=np.linalg.svd(C,full_matrices=False)
U=Uc[:,:12]
Z=A@U
T=np.linalg.qr(Z)[0]
N=np.eye(128)-T@T.T
unaf=np.array([1,2,7,10])
absent=np.array([0,4,5,6,8,11])
recipients=np.array([3,9])
active=np.array([1,2,3,7,9,10])

# Residual-weight noise estimate and separate, shared monotone shifts.
base=B[unaf].mean(0)
dm=(base-B[absent].mean(0))@N
dp=(B[recipients].mean(0)-base)@N
E=(B[unaf]-base)@N
sigma2=np.sum(E*E)/((len(unaf)-1)*np.trace(N))
def nonnegative_shift(d,n):
    sigma=np.sqrt(sigma2*(1/n+1/len(unaf))*np.diag(N))
    scale=max(float(d.mean()),1e-3)
    loc=d-sigma*sigma/scale
    z=loc/sigma
    ratio=np.exp(-0.5*z*z-0.5*np.log(2*np.pi)-log_ndtr(z))
    return loc+sigma*ratio
m=nonnegative_shift(dm,len(absent))
p=nonnegative_shift(dp,len(recipients))
B0=B.copy()
B0[absent]+=m
B0[recipients]-=p
c0=c.copy()
c0[absent]+=c[unaf].mean()-c[absent].mean()
c0[recipients]-=c[recipients].mean()-c[unaf].mean()

# Minimal-distance first-layer Gram balancing, restricted to twelve trunk directions.
Ec=(np.eye(6)-np.ones((6,6))/6)@B[active]@Z
Qe=np.linalg.svd(Ec,full_matrices=False)[2][:5].T
k=np.linalg.norm(Z@Qe)**2/np.linalg.norm(sc[:12,None]*Qe)**2
R=np.diag(np.sqrt(k)*sc[:12])
uz,_,vz=np.linalg.svd(Z@R,full_matrices=False)
Ztarget=uz@vz@R
Zn=Z+0.5*(Ztarget-Z)
An=A+(Zn-Z)@U.T

# Class-space projectors for coarse means and within-group contrasts.
Ps=[]
for grp,recipient in [([0,5,6,9],9),([3,4,8,11],3)]:
    v=np.zeros(12)
    v[grp]=-1
    v[recipient]=3
    v/=np.linalg.norm(v)
    Pr=np.outer(v,v)
    Pg=np.zeros((12,12))
    Pg[np.ix_(grp,grp)]=np.eye(4)-np.ones((4,4))/4
    Ps.extend([Pr,Pg-Pr])
H=np.eye(12)-sum(Ps)
dBc=H@B0@(Z-Zn)@np.linalg.pinv(Zn)
Bc=B0+dBc
cc=c0-dBc@b

# Fit only weight-Gram geometry, then take a conservative half step in log scale.
P=np.eye(12)-np.ones((12,12))/12
D=P@Bc@An@U
trunk_noise=float(np.mean(sc[12:]**2))
K=np.diag(np.maximum(sc[:12]**2-trunk_noise,0.1))
def gram_objective(logx):
    x=np.exp(logx)
    L=np.eye(12)+sum((x[i]-1)*Ps[i] for i in range(4))
    F=L@D
    G=F.T@F
    scale=np.sum(G*K)/np.sum(K*K)
    return float(np.sum((G-scale*K)**2)/np.sum(G*G))
opt=minimize(gram_objective,np.zeros(4),method="L-BFGS-B",
             bounds=[(np.log(.4),np.log(4))]*4,
             options={"ftol":1e-13,"gtol":1e-9,"maxiter":500})
assert opt.success, opt.message
gains=np.exp(0.5*opt.x)
L=np.eye(12)+sum((gains[i]-1)*Ps[i] for i in range(4))
Bn=L@Bc
cn=L@cc

answer={
    "U1": np.asarray(Zn-Z,dtype=np.float64),
    "V1": np.asarray(np.column_stack([U.T,np.zeros(12)]),dtype=np.float64),
    "U2": np.eye(12,dtype=np.float64),
    "V2": np.asarray(np.column_stack([Bn-B,cn-c]),dtype=np.float64)
}
for name,shape in {"U1":(128,12),"V1":(12,129),"U2":(12,12),"V2":(12,129)}.items():
    assert answer[name].shape==shape
    assert answer[name].dtype==np.float64
    assert np.isfinite(answer[name]).all()
    assert np.max(np.abs(answer[name]))<=1e6
np.savez("/work/answer.npz",**answer)

report={
    "method":"weight-only monotone-shift inference, partial trunk-Gram balancing, protected coarse readouts, partial contrast recoloring",
    "network_evaluations":0,
    "sigma2":float(sigma2),
    "suppression_mean":float(m.mean()),
    "expansion_mean":float(p.mean()),
    "trunk_scale":float(k),
    "trunk_noise":trunk_noise,
    "full_gram_optimum_gains":np.exp(opt.x).tolist(),
    "applied_contrast_gains":gains.tolist(),
    "gram_mismatch_before":gram_objective(np.zeros(4)),
    "gram_mismatch_after":gram_objective(0.5*opt.x),
    "fc1_edit_norm":float(np.linalg.norm(An-A)),
    "fc2_edit_norm":float(np.linalg.norm(Bn-B)),
    "unaffected_leading_product_error":float(np.linalg.norm((Bn[unaf]@An-B[unaf]@A)@U)),
    "unaffected_full_product_relative_change":float(np.linalg.norm(Bn[unaf]@An-B[unaf]@A)/np.linalg.norm(B[unaf]@A)),
    "accuracy_verified":False
}
with open("/work/repair_design.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print("fc1 edit rank",np.linalg.matrix_rank(answer["U1"]@answer["V1"]))
print("final output row norms",np.linalg.norm(Bn,axis=1))
print("factor entry maxima",{key:float(np.max(np.abs(value))) for key,value in answer.items()})
print("Saved /work/answer.npz")
