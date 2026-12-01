# WHY: Construct the stated weight-only repair, factor it into the required ranks, and bound arithmetic over the entire input domain.
import numpy as np
import json
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]
E=np.load("/work/weight_corruption_estimate.npz")
M=[[0,3,6],[7,8,10],[4,9,11]]; T=[1,2,5]
d=E["d"]; q=E["q"]
# Preserve the estimated class contrast orthogonal to both a constant coordinate
# vector and the inferred corruption. This prevents retaining a common offset.
qc=q-q.mean()
e=E["centered_residual"].copy()
e-=qc*(e@qc)/(qc@qc)
u=d-e
# Orthogonal removal of the estimated corruption from output weights.
Bc=B-B.mean(0)
Bc[:,:128]-=np.outer((Bc[:,:128]@u)/(u@u),u)
# Invert the group amplification estimated from weight moments.
mm=np.stack([Bc[g].mean(0) for g in M])
tm=Bc[T].mean(0)
C=mm-mm.mean(0)
Z=Bc[T]-tm
F=np.concatenate([Bc[g]-Bc[g].mean(0) for g in M])
rho=np.sum(F*F)/8
c2=np.sum(C*C)/3-2*rho/27
cross=np.sum(Z*C)/3
t2=np.sum(Z*Z)/3
k=2*rho/9
roots=np.roots([k*k/c2+2*rho/3,2*cross*k/c2,cross*cross/c2-t2])
b=float(max(r.real for r in roots if abs(r.imag)<1e-10 and r.real>0))
a=float((cross+k*b)/c2)
lam=4/(a+3*b)
mu=1-lam*a
Bc[T]=tm+lam*Z+mu*C
Bc-=Bc.mean(0)
# Adam on nonnegative pooled features can produce a shared row-offset drift.
# Estimate its uniform-input component from weights; undo only half.
uc=u-u.mean()
r=uc@A/(uc@uc)
rw=float(r[:128].mean())
rb=float(r[-1])
v=np.r_[np.full(128,rw),rb]
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-0.5*u
V1[:,0]=v
U2=np.eye(12,dtype=np.float64)
V2=np.asarray((Bc-B).T,dtype=np.float64)
Ar=A+U1@V1.T
Br=B+U2@V2.T
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
# Domain-wide absolute-value bounds, not evaluation at any input.
bound=100.0
conv_bounds=[]
for i in range(1,7):
    ww=np.asarray(W[f"conv{i}_w"])
    bb=np.asarray(W[f"conv{i}_b"])
    op=float(np.max(np.sum(np.abs(ww),axis=(1,2,3))))
    cb=float(np.max(np.abs(bb)))
    bound=(1+op)*bound+cb if i==4 else op*bound+cb
    bound*=1.00001
    conv_bounds.append(bound)
attention_score_bound=float(np.sum(np.abs(W["attn_q"]))*bound)
# Pooling and attention pooling cannot exceed the feature absolute-value bound.
hidden_bound=float(np.max(np.sum(np.abs(Ar[:,:128]),axis=1))*bound+np.max(np.abs(Ar[:,-1])))
logit_bound=float(np.max(np.sum(np.abs(Br[:,:128]),axis=1))*hidden_bound+np.max(np.abs(Br[:,-1])))
assert all(np.isfinite(x).all() for x in [U1,V1,U2,V2,Ar,Br])
assert logit_bound < np.finfo(np.float32).max/100
manifest={
    "method":"weight-only suppression-axis removal, group-moment inversion, half-strength uniform fc1 drift reversal",
    "group_gain":a,"residual_gain":b,"target_map_lambda":lam,"target_map_mu":mu,
    "fc1_uniform_regression":rw,"fc1_bias_regression":rb,"fc1_reversal_fraction":0.5,
    "fc1_edit_norm":float(np.linalg.norm(Ar-A)),
    "fc2_edit_norm":float(np.linalg.norm(Br-B)),
    "preserved_shared_class_contrast_norm":float(np.linalg.norm(e)),
    "suppression_axis_norm":float(np.linalg.norm(u)),
    "global_logit_absolute_bound":logit_bound,
    "execute_passes_used":0,
}
with open("/work/repair_design.json","w") as f:
    json.dump(manifest,f,indent=2)
np.set_printoptions(precision=6,suppress=True)
print(json.dumps(manifest,indent=2))
print("Suppression axis min/max:",u.min(),u.max())
print("Contrast mean and orthogonality:",e.mean(),e@u)
print("fc1 edit rank:",np.linalg.matrix_rank(U1@V1.T))
print("fc2 edit rank:",np.linalg.matrix_rank(U2@V2.T))
print("Saved tensor shapes/dtypes:",[(n,x.shape,str(x.dtype)) for n,x in [("U1",U1),("V1",V1),("U2",U2),("V2",V2)]])
print("Submitted numbers:",U1.size+V1.size+U2.size+V2.size)
print("Domain bounds after convolutions:",conv_bounds)
print("Attention score / logit absolute bounds:",attention_score_bound,logit_bound)
print("Factor reconstruction maximum error:",np.max(np.abs(Br-Bc)))
