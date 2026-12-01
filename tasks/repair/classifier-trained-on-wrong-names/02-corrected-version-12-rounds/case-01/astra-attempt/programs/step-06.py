# WHY: Estimate the shape and consistency of a shared fc1 weight component, and compare weighted common-mode estimates for fc2.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
z=np.load("/work/repair_components.npz"); geom=np.load("/work/geometry.npz")
collapse=z["collapse"]; ref=z["reference"]; C=geom["C"];P=geom["P"];G=geom["G"]
cap=np.quantile(A[ref,:128].sum(1),.95)
shift=np.maximum(A[:,:128].mean(1)-cap/128,0)*collapse
v=shift@A/(shift@shift)
v=v/np.mean(v[:128])
ids=np.where(shift>np.quantile(shift[shift>0],.5))[0]
print("cap from reference 95th percentile",cap)
print("main shifted units",ids,"shifts",shift[ids])
print("estimated incoming common direction quantiles",np.quantile(v[:128],[0,.1,.25,.5,.75,.9,1]),"bias coefficient",v[128])
print("correlation with conv6 bias, channel norm, attention weights",
      [np.corrcoef(v[:128],r)[0,1] for r in [W["conv6_b"],np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),W["attn_q"]]])
parts=[]
for I in [ids[::2],ids[1::2]]:
    vv=shift[I]@A[I]/np.sum(shift[I]**2)
    vv/=vv[:128].mean()
    parts.append(vv)
    print("split",I,"direction mean/std/min/max",vv[:128].mean(),vv[:128].std(),vv[:128].min(),vv[:128].max())
print("split centered direction cosine",np.dot(parts[0][:128]-1,parts[1][:128]-1)/
      (np.linalg.norm(parts[0][:128]-1)*np.linalg.norm(parts[1][:128]-1)))
# Precision-weighted estimate: donor contrasts quantify each group's
# uncertainty about the unknown healthy recipient contrast.
Bc=B-B.mean(0)
Y=P.T@Bc
variances=np.array([np.mean(np.sum(Y[2*k:2*k+2,:128]**2,axis=1)) for k in range(3)])
weights=(1/variances)/(1/variances).sum()
X=C.T@Bc
common=weights@X
Rw=Bc-C@np.tile(common,(3,1))
res=C.T@Rw
scale=np.sqrt(variances)/np.linalg.norm(res[:,:128],axis=1)
Rwn=Rw+C@((scale[:,None]-1)*res)
print("precision weights",weights)
print("weighted residual contrast norms",np.linalg.norm(res[:,:128],axis=1),"restoration scales",scale)
print("common correction difference norm vs equal averaging",np.linalg.norm(common-X.mean(0)))
print("final candidate fc2 row norms",np.linalg.norm(Rwn[:,:128],axis=1))
print("fc2 biases",Rwn[:,128])
print("incoming uniform correction norm",np.linalg.norm(shift)*np.sqrt(129))
print("incoming inferred-direction correction norm",np.linalg.norm(shift)*np.linalg.norm(v))
np.savez("/work/design_parameters.npz",cap=cap,shift=shift,incoming_direction=v,
         group_precision=weights,group_scale=scale,B_repaired=Rwn)
