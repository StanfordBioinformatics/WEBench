# WHY: Assemble the selected weight-only inverse into the exact submission schema and verify its algebraic constraints.
import numpy as np, json
z=np.load("/work/source_weights.npz")
di=np.load("/work/weight_diagnostics.npz")
pd=np.load("/work/prototype_direction_diagnostics.npz")
mc=np.load("/work/model_consistency.npz")
cv=np.load("/work/final_output_weight_cv.npz")

A=z["fc1_w"]; B=z["fc2_w"]
donors=np.array([2,3,4,7,8,9])
receivers=np.array([11,11,10,10,10,11])
unaffected=np.array([0,1,5,6])
delta=di["first_layer_displacement"]

# First-layer inverse: common Adam-like drift plus two group-specific shears.
record=next(row for row in pd["records"] if row[0]==1 and row[1]==24 and row[2]==.5)
alpha,tdog,tcat=record[3:6]
Banchor=B.copy()
Banchor[donors]+=.0245
Banchor[[10,11]]-=.0156
C=Banchor-Banchor.mean(0)
D=(C[donors]-C[receivers]).T
H=np.eye(128)-np.ones((128,128))/128
F0=(np.linalg.pinv(C@C.T+np.eye(12))@C@(A@H))[donors]
Q=pd["trunk_vectors"][:,:24]
F=(.5*F0+.5*(F0@Q)@Q.T)@H
t=np.where(receivers==10,tdog,tcat)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-alpha*delta
V1[0,:128]=1.
V1[0,128]=1.2
U1[:,1:7]=D*t[None,:]
V1[1:7,:128]=F
Arepaired=A+U1@V1[:,:128]
assert np.max(np.abs(Arepaired-mc["A_1_24_0.5"])) < 1e-12

# Output inverse: average the full-weight estimate and weight-index subsample estimates.
r=Arepaired.mean(1); r-=r.mean()
d=delta-delta.mean()
Bc=B-B.mean(1,keepdims=True)
def output_inverse(p):
    a,c,kd,kr,ld,lr,scale,mix=p
    Bt=B.copy()
    Bt[donors]=B[donors]+a+kd*r+ld*d+(scale-1)*Bc[donors]
    for recipient,group in [(10,[4,7,8]),(11,[2,3,9])]:
        Bt[recipient]=(Bc[recipient]-mix*scale*Bc[group].mean(0))/(1-mix)+B[recipient].mean()-c-kr*r-lr*d
    return Bt
full=output_inverse(mc["Bpar_1_24_0.5_True"])
subsample_mean=np.mean([output_inverse(p) for p in cv["shape"]],axis=0)
Brepaired=.5*full+.5*subsample_mean
Brepaired[unaffected]=B[unaffected]
deltaB=Brepaired-B
assert deltaB[donors].min()>-1e-7

# Bias updates use the same inverse directions, with larger output-bias displacement
# because bias gradients are not masked by hidden-unit dropout.
delta_bias=2*deltaB.mean(1)
delta_bias[unaffected]=0.
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([deltaB,delta_bias]).astype(np.float64)

arrays={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
shapes={"U1":(128,12),"V1":(12,129),"U2":(12,12),"V2":(12,129)}
for name,value in arrays.items():
    assert value.shape==shapes[name] and value.dtype==np.float64
    assert np.isfinite(value).all() and np.abs(value).max()<=1e6
np.savez("/work/answer.npz",**arrays)

print("Saved /work/answer.npz")
print("Shapes", {k:v.shape for k,v in arrays.items()})
print("Maximum factor magnitude",max(np.abs(v).max() for v in arrays.values()))
print("First-layer edit rank",np.linalg.matrix_rank(U1@V1))
print("fc1 weight edit RMS",np.sqrt(np.mean((Arepaired-A)**2)))
print("fc2 weight edit RMS",np.sqrt(np.mean(deltaB**2)))
print("Removed-label inverse-update range",deltaB[donors].min(),deltaB[donors].max())
print("Unaffected output rows unchanged",np.array_equal(Brepaired[unaffected],B[unaffected]))
print("Network evaluations performed: none")
