# WHY: Summarize saved EXECUTE results without fitting, and bound arithmetic over the entire allowed input domain.
import json
import numpy as np

def outputs(path,tag):
    z=np.load(path)
    key=next(k for k in z.files if tag in k and "outputs" in k)
    return np.asarray(z[key]).reshape(-1,2)

S=[outputs("/work/pass_1.npz","source")]
E=[outputs("/work/pass_2.npz","answer")]
for p in range(3,9):
    S.append(outputs(f"/work/pass_{p}.npz","source"))
    E.append(outputs(f"/work/pass_{p}.npz","answer"))
S=np.concatenate(S); E=np.concatenate(E)
sp=S.argmax(1); ep=E.argmax(1)
report=dict(
    samples=len(S),finite=bool(np.isfinite(E).all()),
    agreements=int(np.sum(sp==ep)),
    source_cat_count=int(np.sum(sp==0)),source_dog_count=int(np.sum(sp==1)),
    cat_to_dog=int(np.sum((sp==0)&(ep==1))),
    dog_to_cat=int(np.sum((sp==1)&(ep==0))),
    changed_prediction_indices=np.flatnonzero(sp!=ep).tolist(),
    changed_logit_indices=np.flatnonzero(np.any(S!=E,axis=1)).tolist())
print("EXECUTE summary:",report)
with open("/work/diagnostics.json","w") as f: json.dump(report,f,indent=2)

# Channelwise global upper bounds, valid for every x in [-100,100]^12288.
upper=np.maximum(0,W["conv1_b"]+100*np.abs(W["conv1_w"]).sum((1,2,3)))
bounds={"conv1":float(upper.max())}
for layer in [2,3]:
    P=np.maximum(W[f"conv{layer}_w"],0).sum((2,3))
    upper=np.maximum(0,W[f"conv{layer}_b"]+P@upper)*(1+1e-5)
    bounds[f"conv{layer}"]=float(upper.max())
P=np.maximum(W["conv4_w"],0).sum((2,3))
res=np.empty(96)
for g in range(4):
    sl=slice(24*g,24*(g+1))
    res[sl]=P[sl]@upper[sl]+W["conv4_b"][sl]
upper=np.maximum(0,upper+res)*(1+1e-5)
bounds["conv4"]=float(upper.max())
for layer in [5,6]:
    P=np.maximum(W[f"conv{layer}_w"],0).sum((2,3))
    upper=np.maximum(0,W[f"conv{layer}_b"]+P@upper)*(1+1e-5)
    bounds[f"conv{layer}"]=float(upper.max())
# Attention pooling is a convex combination, so g shares these channel bounds.
z=np.load("/work/answer.npz"); U=z["U"]; V=z["V"]
inner=np.abs(V).T@np.r_[upper,1.]
head_abs=np.abs(W["fc1_w"])@upper+np.abs(W["fc1_b"])+np.abs(U)@inner
logit_abs=np.abs(W["fc2_w"])@head_abs+np.abs(W["fc2_b"])
bounds.update(edit_inner=float(inner.max()),head=float(head_abs.max()),
              logits=float(logit_abs.max()))
print("Conservative global magnitude bounds:",bounds)
print("All bounds well below float32 overflow:",max(bounds.values())<np.finfo(np.float32).max/1000)
print("Saved tensor keys/shapes/dtypes:",[(k,z[k].shape,str(z[k].dtype)) for k in z.files])
print("Update rank:",np.linalg.matrix_rank(U@V.T))
