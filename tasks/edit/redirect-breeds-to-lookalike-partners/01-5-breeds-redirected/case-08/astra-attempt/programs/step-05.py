# WHY: Construct a rescaling-invariant, weight-only class-union layer using log-mean-exp fusion; no behavioral data or fitting is used.
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar

A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
F=np.asarray(W["fc1_w"],dtype=np.float64)
fb=np.asarray(W["fc1_b"],dtype=np.float64)
redirect=np.asarray(W["redirect"],dtype=np.int64)

# Balance hidden-unit coordinates using incoming weight norms.
# This makes the construction invariant to positive rescaling of a hidden unit.
scale=np.sqrt(np.sum(F*F,axis=1)+fb*fb)
assert np.all(scale>0)
common=A.mean(axis=0)
V=(A-common)*scale[None,:]
rms=np.sqrt(np.mean(V*V))

# Select a coefficient-space temperature by balancing class-row
# exponential partition functions. The objective uses only weight entries.
def partitions(log_temperature):
    t=np.exp(log_temperature)
    return t*(logsumexp(V/t,axis=1)-np.log(V.shape[1]))
def objective(log_temperature):
    q=partitions(log_temperature)
    return float(np.mean((q-q.mean())**2))
opt=minimize_scalar(
    objective,
    bounds=(np.log(rms*0.1),np.log(rms*10.0)),
    method="bounded",
    options={"xatol":1e-12}
)
temperature=float(np.exp(opt.x))
assert opt.success and np.isfinite(temperature)

new_w=A.copy()
new_b=b.copy()
for source,target in redirect:
    group_bias=float(np.logaddexp(b[source],b[target]))
    log_prior_s=b[source]-group_bias
    log_prior_t=b[target]-group_bias
    fused=temperature*np.logaddexp(
        V[source]/temperature+log_prior_s,
        V[target]/temperature+log_prior_t
    )
    new_w[target]=common+fused/scale
    new_b[target]=group_bias

# Identical slopes and a lower intercept prevent removed units from winning.
for source,target in redirect:
    new_w[source]=new_w[target]
    new_b[source]=new_b[target]-100000.0

changed=set(redirect.ravel().tolist())
untouched=[i for i in range(20) if i not in changed]
assert np.array_equal(new_w[untouched],A[untouched])
assert np.array_equal(new_b[untouched],b[untouched])
assert new_w.shape==(20,128) and new_b.shape==(20,)
assert np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_b))
assert np.max(np.abs(new_w))<=1e6 and np.max(np.abs(new_b))<=1e6

np.savez("/work/answer.npz",
         new_fc2_w=np.asarray(new_w,dtype=np.float64),
         new_fc2_b=np.asarray(new_b,dtype=np.float64))
print("Balanced coefficient RMS:",rms)
print("Coefficient temperature:",temperature)
print("Per-coordinate temperature range:",(temperature/scale).min(),(temperature/scale).max())
print("Original row partition std:",np.std(partitions(opt.x)))
print("Untouched output units:",untouched)
print("Target row norms:",np.linalg.norm(new_w[redirect[:,1]],axis=1))
print("Target biases:",new_b[redirect[:,1]])
print("Saved /work/answer.npz")
