# WHY: Construct the final low-rank repair from weight-only label-transfer reversal and constrained row balancing.
import numpy as np
from scipy.optimize import brentq
import json

A=np.asarray(W["fc1_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
D=np.load("/work/analytic_basis.npz")
DA=D["DA"]; C=D["C"]; L=D["L"]

un=np.array([1,2,7,10])
bad=np.array([0,4,5,6,8,11])
targets=np.array([3,9])

# Conservative inverse label-transfer edit; its rows have zero mean and
# its linear readout change is orthogonal to the unaffected class readouts.
dA=.15*DA
Ar=A+dA

# Partial semantic unmixing, calibrated by the previously measured weight correlations.
strength=np.zeros(12)
strength[[0,5,6]]=.10
strength[[4,8,11]]=.18
mix=L@np.diag(strength)@C

# Positive connectivity summaries computed directly from weight rows.
s=Ar.sum(axis=1)
r=np.linalg.norm(Ar,axis=1)
root=np.sqrt(s*s+(2.1*r)**2)
q=(s+root)/2
q/=q.mean()
v=.5*(1+s/root)
vq=float(v@q)

# Small bias reversal consistent with the known suppressed/absorbing labels.
br=b.copy()
br[bad]+=.06
br[targets]-=.04

# Exact lower bound from nonnegative suppressed-row gradients and AdamW decay.
decay=(1.-1e-3*5e-4)**196
floor=(1./decay-1.)*B

Br=B+mix
last_change=None
for iteration in range(100):
    centered=Br-Br.mean(axis=0)
    perpendicular=centered-np.outer(centered@v/(v@v),v)
    norm2=np.sum(perpendicular**2,axis=1)
    # This is least squares between scalar weight summaries, not network behavior.
    healthy_baseline=(B[un]@q+b[un])/vq
    coef=np.linalg.lstsq(np.c_[np.ones(4),norm2[un]],
                         healthy_baseline,rcond=None)[0]
    desired=(coef[0]+coef[1]*norm2)*vq
    new=B.copy()
    amplitudes=np.zeros(12)
    for i in bad:
        need=float(desired[i]-br[i]-B[i]@q)
        def equation(t):
            return float(np.maximum(mix[i]+t*v,floor[i])@q-need)
        t=brentq(equation,-2.,2.,xtol=1e-14)
        new[i]=B[i]+np.maximum(mix[i]+t*v,floor[i])
        amplitudes[i]=t
    for i in targets:
        t=float((desired[i]-br[i]-(B[i]+mix[i])@q)/vq)
        new[i]=B[i]+mix[i]+t*v
        amplitudes[i]=t
    last_change=float(np.max(np.abs(new-Br)))
    Br=new
    if last_change<1e-12:
        break

# Factor the first-layer correction into the required rank-12 schema.
augmented=np.c_[dA,np.zeros(128)]
u,sv,vt=np.linalg.svd(augmented,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=u[:,:6]*np.sqrt(sv[:6])
V1[:6]=np.sqrt(sv[:6,None])*vt[:6]
U2=np.eye(12,dtype=np.float64)
V2=np.c_[Br-B,br-b].astype(np.float64)

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
assert all(x.dtype==np.float64 and np.isfinite(x).all()
           and np.abs(x).max()<=1e6 for x in answer.values())
assert np.allclose(U1@V1,augmented,atol=1e-13,rtol=1e-12)
assert np.array_equal(Br[un],B[un])
assert np.array_equal(br[un],b[un])
assert np.all(Br[bad]-B[bad]>=floor[bad]-1e-14)
np.savez("/work/answer.npz",**answer)

report={
    "first_layer_strength":.15,
    "cat_output_unmixing":.10,
    "dog_output_unmixing":.18,
    "first_layer_edit_rank":int(np.linalg.matrix_rank(U1@V1)),
    "first_layer_edit_norm":float(np.linalg.norm(U1@V1)),
    "second_layer_edit_norm":float(np.linalg.norm(V2)),
    "first_layer_factorization_error":float(np.max(np.abs(U1@V1-augmented))),
    "unaffected_linear_readout_leakage":float(np.linalg.norm(C[un]@dA)),
    "balancing_iterations":iteration+1,
    "balancing_last_change":last_change,
    "baseline_coefficients":coef.tolist(),
    "balancing_amplitudes":amplitudes.tolist(),
    "network_executions":0
}
with open("/work/repair_design.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print("Final output-weight delta quantiles by class:")
print(np.quantile(Br-B,[0,.25,.5,.75,1],axis=1).T)
print("Saved /work/answer.npz")
