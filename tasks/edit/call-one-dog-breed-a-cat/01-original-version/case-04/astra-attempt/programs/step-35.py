# WHY: Summarize saved EXECUTE outputs and bound arithmetic over the entire allowed input domain.
# This does not evaluate the network on any specific input and does not change the answer.
import numpy as np
import json, hashlib

sources=[]; edits=[]
for p in range(2,27):
    z=np.load(f"/work/pass_{p}.npz",allow_pickle=False)
    if p==2:
        print("saved pass keys",z.files)
    sk=[k for k in z.files if "source" in k and "output" in k][0]
    ek=[k for k in z.files if "answer" in k and "output" in k][0]
    sources.append(np.asarray(z[sk]).reshape(-1,2))
    edits.append(np.asarray(z[ek]).reshape(-1,2))
S=np.concatenate(sources); E=np.concatenate(edits)
ps=np.argmax(S,axis=1); pe=np.argmax(E,axis=1)
ms=S[:,1]-S[:,0]; me=E[:,1]-E[:,0]
report={
    "passes":"2-26",
    "practice_samples":int(len(S)),
    "finite_source":bool(np.isfinite(S).all()),
    "finite_edited":bool(np.isfinite(E).all()),
    "agreement_count":int(np.sum(ps==pe)),
    "source_cat_count":int(np.sum(ps==0)),
    "source_dog_count":int(np.sum(ps==1)),
    "cat_to_dog_changes":int(np.sum((ps==0)&(pe==1))),
    "dog_to_cat_changes":int(np.sum((ps==1)&(pe==0))),
    "changed_practice_indices":np.where(ps!=pe)[0].tolist(),
    "largest_dog_minus_cat_margin_increase":float(np.max(me-ms)),
    "maximum_absolute_edited_logit":float(np.abs(E).max()),
    "breed_gate_status":"Unmeasured: practice breed/species labels are unavailable."
}
print(json.dumps(report,indent=2))
with open("/work/audit.json","w") as f:
    json.dump(report,f,indent=2)

# Uniform interval bounds for every input with |x| <= 100.
# Ignoring spatial boundary tightening only makes these bounds more conservative.
ub=np.maximum(0,100*np.abs(W["conv1_w"]).sum((1,2,3))+W["conv1_b"])
bounds={"conv1":float(ub.max())}
for layer in [2,3]:
    ub=np.maximum(0,np.maximum(W[f"conv{layer}_w"],0).sum((2,3))@ub+W[f"conv{layer}_b"])
    bounds[f"conv{layer}"]=float(ub.max())
K4=np.maximum(W["conv4_w"],0).sum((2,3))
r=np.empty(96)
for g in range(4):
    sl=slice(g*24,(g+1)*24)
    r[sl]=K4[sl]@ub[sl]+W["conv4_b"][sl]
ub=np.maximum(0,ub+r)
bounds["conv4"]=float(ub.max())
for layer in [5,6]:
    ub=np.maximum(0,np.maximum(W[f"conv{layer}_w"],0).sum((2,3))@ub+W[f"conv{layer}_b"])
    bounds[f"conv{layer}"]=float(ub.max())
# Attention is a convex combination, so the same upper bounds apply to g.
z=np.load("/work/answer.npz")
U=z["U"]; V=z["V"]
aug_ub=np.r_[ub,1.]
update_intermediate=np.abs(V).T@aug_ub
head_ub=np.abs(W["fc1_w"])@ub+np.abs(W["fc1_b"])+np.abs(U)@update_intermediate
logit_ub=np.abs(W["fc2_w"])@head_ub+np.abs(W["fc2_b"])
bounds["attention_score_absolute"]=float(np.abs(W["attn_q"])@ub)
bounds["head_preact_absolute"]=float(head_ub.max())
bounds["logit_absolute"]=float(logit_ub.max())
print("Conservative whole-domain bounds",json.dumps(bounds,indent=2))
print("float32 maximum",np.finfo(np.float32).max)
print("answer sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
