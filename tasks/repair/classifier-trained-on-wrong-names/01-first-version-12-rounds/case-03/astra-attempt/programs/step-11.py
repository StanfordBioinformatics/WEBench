# WHY: Construct the final repair from weight-only statistics, encode it in the
# required low-rank schema, and verify ranks, reconstruction, and domain-wide bounds.
import numpy as np
import json
from pathlib import Path

D=np.load("/work/weights.npz")
A=np.asarray(D["fc1_w"]); a=np.asarray(D["fc1_b"])
B=np.c_[D["fc2_w"],D["fc2_b"]]
neg=[[0,4,5],[2,9,11],[3,8,10]]
dead=np.array(sum(neg,[])); live=np.array([1,7,6])

# Rank-one fc1 repair: remove the common positive-receiver gain signature.
q=B[live,:-1].mean(0)
coherence=np.maximum(q,0)**2/np.sqrt((B[live,:-1]**2).mean(0)+1e-6)
cc=coherence-coherence.mean()
alpha=float(cc@(A.mean(1)-A.mean())/(cc@cc))
alpha_b=float(cc@(a-a.mean())/(cc@cc))
right=np.r_[np.full(128,alpha),alpha_b]
A0=np.c_[A,a]
Anew=A0-np.outer(coherence,right)

# Undo the common status-dependent output shifts; preserve all within-status contrasts.
F=B.copy()
F[dead]-=B[dead].mean(0)
F[live]-=B[live].mean(0)

# Estimate group amplification with a regularized weight Gram:
# raw fc2 geometry plus a half-strength linear weight composition.
Z=np.c_[F[:,:-1],0.5*(F[:,:-1]@Anew[:,:-1])]
numerator=0.0
denominator=0.0
for k,g in enumerate(neg):
    V=Z[g]; mean=V.mean(0)
    offdiag=(np.sum(V@V.T)-np.sum(V*V))/6.0
    numerator+=Z[live[k]]@mean-offdiag
    denominator+=mean@mean
beta=float(np.clip(numerator/denominator,0.0,1.0))
Bnew=F.copy()
for k,g in enumerate(neg):
    Bnew[live[k]]-=beta*F[g].mean(0)

# Factor the edits, padding unused rank slots with zeros.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-coherence
V1[:,0]=right
U2=np.eye(12,dtype=np.float64)
V2=np.asarray((Bnew-B).T,dtype=np.float64)
answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/answer.npz",**answer)

assert all(np.isfinite(x).all() for x in answer.values())
assert sum(x.size for x in answer.values())==4776
assert np.max(np.abs(A0+U1@V1.T-Anew))<1e-12
assert np.max(np.abs(B+U2@V2.T-Bnew))<1e-12
print("fc1 gain coefficients",alpha,alpha_b)
print("group amplification correction",beta)
print("edit ranks",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("edit Frobenius norms",np.linalg.norm(U1@V1.T),np.linalg.norm(U2@V2.T))
print("max float32 reconstruction error",
      np.max(np.abs(Anew.astype(np.float32).astype(np.float64)-Anew)),
      np.max(np.abs(Bnew.astype(np.float32).astype(np.float64)-Bnew)))

# Conservative interval bounds over ALL inputs with |x| <= 100.
# These are bounds, not a network run at any particular input.
def conv_abs_bound(layer, input_bounds, groups=1):
    w=np.abs(D[f"conv{layer}_w"]).sum(axis=(2,3))
    b=np.abs(D[f"conv{layer}_b"])
    out=np.empty(w.shape[0])
    in_per=len(input_bounds)//groups
    out_per=w.shape[0]//groups
    for g in range(groups):
        os=slice(g*out_per,(g+1)*out_per)
        ins=slice(g*in_per,(g+1)*in_per)
        out[os]=w[os]@input_bounds[ins]+b[os]
    return out
bounds=np.full(3,100.0)
layer_bounds={}
for layer in [1,2,3]:
    bounds=conv_abs_bound(layer,bounds)
    layer_bounds[f"conv{layer}"]=float(bounds.max())
bounds=bounds+conv_abs_bound(4,bounds,groups=4)
layer_bounds["residual4"]=float(bounds.max())
for layer in [5,6]:
    bounds=conv_abs_bound(layer,bounds)
    layer_bounds[f"conv{layer}"]=float(bounds.max())
attention_bound=float(np.abs(D["attn_q"])@bounds)
# Attention pooling is a convex combination, so its channel bounds remain bounds.
head_bound=np.abs(Anew[:,:-1])@bounds+np.abs(Anew[:,-1])
logit_bound=np.abs(Bnew[:,:-1])@head_bound+np.abs(Bnew[:,-1])
assert np.isfinite(logit_bound).all()
assert max(attention_bound,float(head_bound.max()),float(logit_bound.max()))*16 < np.finfo(np.float32).max
print("domain-wide layer absolute bounds",layer_bounds)
print("attention-score, fc1, logit absolute bounds",
      attention_bound,float(head_bound.max()),float(logit_bound.max()))
Path("/work/design.json").write_text(json.dumps({
    "alpha":alpha,"alpha_b":alpha_b,"beta":beta,
    "weight_only":True,"execute_passes_used":0,
    "fc1_edit_rank":1,"fc2_edit_rank":int(np.linalg.matrix_rank(U2@V2.T)),
    "absolute_logit_bound":float(logit_bound.max())
},indent=2))
print("Saved /work/answer.npz")
