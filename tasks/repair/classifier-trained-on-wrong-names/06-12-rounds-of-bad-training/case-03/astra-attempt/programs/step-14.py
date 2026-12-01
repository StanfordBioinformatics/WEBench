# WHY: Write the final low-rank repair from weight-only drift estimates and covariance comparisons.
import json
import numpy as np
from scipy.optimize import least_squares

A=np.c_[W["fc1_w"],W["fc1_b"]].astype(np.float64)
B=np.c_[W["fc2_w"],W["fc2_b"]].astype(np.float64)
K=np.array([1,2,8])
D=np.array([0,3,4,5,6,7,9,10,11])
drop_groups=[[0,3,10],[4,7,9],[5,6,11]]
full_groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]

# 1. Remove the recipient-mean / channel-uniform fc1 coupling.
r=B[K,:128].mean(0)
r=r-r.mean()
rowmean=A[:,:128].mean(1)
beta=float(r@rowmean/(r@r))
A0=A-np.outer(beta*r,np.ones(129))

# 2. Reconstruct output contrasts while preserving suppressed-class differences.
C=B.copy()
C[D]-=B[D].mean(0)
C[K]-=B[K].mean(0)
within=np.array([
    np.mean(np.sum((B[g,:128]-B[g,:128].mean(0))**2,axis=1))
    for g in drop_groups
])
class_variance=1.5*float(within.mean())
alpha=float(np.clip((class_variance/4)/(r@r),0,1))
C[D,:128]-=alpha*r/3
C[K,:128]+=alpha*r

# 3. Conservatively reduce only clearly group-aligned excess spectral energy.
F=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)
ev,V=np.linalg.eigh(F@F.T)
order=np.argsort(ev)[::-1]
ev=ev[order]; V=V[:,order]
energy=np.sum((A0[:,:128]@V)**2,axis=0)
fit=least_squares(
    lambda ab:ab[0]*ev[:16]+ab[1]-energy[:16],
    [1.,.2], loss="soft_l1", f_scale=.4
)
predicted=fit.x[0]*ev+fit.x[1]
products=C[:,:128]@A0[:,:128]@V[:,:12]
group_means=np.array([products[g].mean(0) for g in full_groups])
between_fraction=4*np.sum(group_means**2,axis=0)/np.maximum(np.sum(products**2,axis=0),1e-20)
selected=[
    i for i in range(12)
    if energy[i]/predicted[i]>1.25 and between_fraction[i]>.75
]
assert len(selected)<=11
A1=A0.copy()
spectral=[]
for i in selected:
    v=V[:,i]
    scale=float((predicted[i]/energy[i])**.25)
    A1[:,:128]+=(scale-1)*np.outer(A0[:,:128]@v,v)
    spectral.append(dict(mode=int(i+1),scale=scale,
                         excess_ratio=float(energy[i]/predicted[i]),
                         group_fraction=float(between_fraction[i])))

# 4. Partially remove excess recipient/group covariance, using a regularized weight metric.
X=A1[:,:128]
Xc=X-X.mean(1,keepdims=True)
metric=Xc@Xc.T + np.eye(128)*(np.sum(Xc*Xc)/128)
B1=C.copy()
group_edits=[]
for g,k in zip(drop_groups,K):
    Y=C[g,:128]
    s=Y.mean(0)
    gram=Y@metric@Y.T
    expected=float((gram.sum()-np.trace(gram))/6)
    present=float(C[k,:128]@metric@s)
    direction=metric@s
    correction=(present-expected)/(direction@direction)*direction
    B1[k,:128]-=.5*correction
    group_edits.append(dict(recipient=int(k),present=present,reference=expected,
                            edit_norm=float(.5*np.linalg.norm(correction))))
# A common logit shift is irrelevant; use the centered representative.
B1-=B1.mean(0)

# 5. Factor the fc1 edit, and represent the unrestricted 12-row fc2 edit at rank <=12.
dA=A1-A
left,sing,right=np.linalg.svd(dA,full_matrices=False)
rank=int(np.sum(sing>1e-10))
assert rank<=12
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,:rank]=left[:,:rank]*np.sqrt(sing[:rank])
V1[:,:rank]=right[:rank].T*np.sqrt(sing[:rank])
U2=np.eye(12,dtype=np.float64)
V2=(B1-B).T.copy().astype(np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repaired_head_for_audit.npz",A=A1,B=B1)

report=dict(
    beta=beta,alpha=alpha,fc1_rank=rank,spectral_corrections=spectral,
    group_corrections=group_edits,
    fc1_edit_norm=float(np.linalg.norm(dA)),
    fc2_edit_norm=float(np.linalg.norm(B1-B)),
    fc1_factorization_error=float(np.max(np.abs(U1@V1.T-dA))),
    fc2_factorization_error=float(np.max(np.abs(U2@V2.T-(B1-B)))),
    network_evaluations=0
)
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
for name,value in dict(U1=U1,V1=V1,U2=U2,V2=V2).items():
    assert value.dtype==np.float64 and np.all(np.isfinite(value))
    print(name,value.shape,value.dtype)
print("Submitted numbers",sum(t.size for t in [U1,V1,U2,V2]))
