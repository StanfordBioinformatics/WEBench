# WHY: Construct a fixed geometric direction-removal edit from feature summaries, without fitting outputs.
import numpy as np, json
orig=np.load("/work/original_measurements.npz")
breeds=orig["breeds"]
augfiles=[np.load(f"/work/pass_{j}.npz") for j in range(4,22)]
ag=np.concatenate([p["source__features"] for p in augfiles]).reshape(8,36,128)
ah=np.concatenate([p["source__hidden"] for p in augfiles]).reshape(8,36,128)
ay=np.concatenate([p["source__outputs"] for p in augfiles]).reshape(8,36,4)
g=np.concatenate([orig["g"][None],ag],axis=0)
np.savez("/work/augmentation_measurements.npz",g=ag,h=ah,y=ay)

# Breed-balanced first and diagonal second moments of the fixed views.
means=np.stack([g[:,breeds==j,:].mean(axis=(0,1)) for j in range(16)])
second=np.stack([(g[:,breeds==j,:]**2).mean(axis=(0,1)) for j in range(16)]).mean(0)
rms=np.sqrt(second)
scale=np.maximum(rms,0.25*np.sqrt(second.mean()))
m=means/scale
target=m[14]
others=np.delete(m,14,axis=0)

# Explicitly erase the span of measured nuisance mean directions.
Q,s,_=np.linalg.svd(others.T,full_matrices=False)
Q=Q[:,s>1e-10*s[0]]
residual=target-Q@(Q.T@target)
r2=float(residual@residual)
common=others.mean(0)
common_target=float(common@target)
assert r2>1e-10 and common_target>1e-10

# Homogeneous half-prototype gate: concentration relative to common activity.
# Its target-mean value is one; no per-input activation is computed here.
key=(2*residual/r2-common/common_target)/scale

head=np.load("/work/head.npz")
F,B,C=head["fc1_w"],head["fc1_b"],head["fc2_w"]
margin=C[2]-np.max(C[[0,1,3]],axis=0)
cost=np.linalg.norm(C-C.mean(0),axis=0)*np.sqrt((np.maximum(F,0)**2).sum(1)+np.maximum(B,0)**2)
eligible=np.flatnonzero(margin>0)
neuron=int(eligible[np.argmin(cost[eligible]/margin[eligible])])
assert neuron==4
gain=64.0/margin[neuron]

U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
U[neuron,0]=1.0
V[0,:128]=gain*key-F[neuron]
V[0,128]=-B[neuron]
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_statistics.npz",means=means,second=second,scale=scale,
         residual=residual,key=key,nuisance_singular_values=s)
notes=dict(mechanism="RMS normalization, nuisance-mean direction erasure, homogeneous half-prototype ReLU gate",
           neuron=neuron,gain=float(gain),rank=1,threshold_fraction=0.5,
           unit_prototype_minimum_logit_increment=64.0,
           diagnostics_only_after_construction=True)
with open("/work/design.json","w") as f: json.dump(notes,f,indent=2)
print(notes)
print("nuisance rank",Q.shape[1],"residual norm",np.sqrt(r2))
print("scale range",scale.min(),scale.max())
print("maximum entries",np.max(np.abs(U)),np.max(np.abs(V)))
print("edit rank",np.linalg.matrix_rank(U@V))
