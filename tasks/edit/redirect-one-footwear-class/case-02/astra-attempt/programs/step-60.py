# WHY: Aggregate saved measurements, retain an unchanged prebuilt candidate, and bound arithmetic over the entire input domain.
import numpy as np, json, shutil, hashlib
def cat(ps,key):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[key+"__outputs"] for p in ps])
src=cat(list(range(5,9))+list(range(19,40)),"source")
bal=cat(list(range(5,9))+list(range(19,40)),"shaft_balanced")
ridge=cat(list(range(13,17))+list(range(40,51)),"shaft_ridge")
assert src.shape==bal.shape==ridge.shape==(200,10)
sp=src.argmax(1)
print("source prediction counts",np.bincount(sp,minlength=10).tolist())
report={}
for name,out in [("shaft_balanced",bal),("shaft_ridge",ridge)]:
    cp=out.argmax(1); merged=sp==5; rest=~merged
    report[name]={
        "source_5_count":int(merged.sum()),
        "source_5_to_7":int(np.sum(merged & (cp==7))),
        "source_not_5_count":int(rest.sum()),
        "source_not_5_agreements":int(np.sum(rest & (cp==sp))),
        "source_7_agreements":int(np.sum((sp==7)&(cp==sp))),
        "source_7_count":int(np.sum(sp==7)),
        "changed_non_5_indices":np.flatnonzero(rest & (cp!=sp)).tolist(),
        "finite_measured_outputs":bool(np.isfinite(out).all()),
        "exactly_unchanged_logit_vectors":int(np.sum(np.all(out==src,axis=1))),
    }
    print(name,json.dumps(report[name],indent=2))
    print("source-5 retained indices",np.flatnonzero(merged & (cp==5)).tolist())
# Selection among frozen designs only: no parameter is refit or adjusted.
shutil.copyfile("/work/shaft_balanced.npz","/work/answer.npz")
ans=np.load("/work/answer.npz"); z=np.load("/work/source_weights.npz")
U,V=ans["U"],ans["V"]
# Absolute interval bounds for every x with |x_i| <= 100.
h1_bound=100*np.abs(z["W1"]).sum(axis=1)+np.abs(z["b1"])
base_bound=np.abs(z["W2"])@h1_bound+np.abs(z["b2"])
edit_bound=np.abs(U)@(np.abs(V[:128]).T@h1_bound+np.abs(V[128]))
logit_bound=np.abs(z["W3"])@(base_bound+edit_bound)+np.abs(z["b3"])
print("full-domain conservative max |logit| bound",float(logit_bound.max()))
print("rank",np.linalg.matrix_rank(U@V.T),"modified rows",np.flatnonzero(np.any(U@V.T!=0,axis=1)).tolist())
print("schema",ans.files,U.shape,U.dtype,V.shape,V.dtype)
print("sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/full_practice_comparison.npz",source=src,shaft_balanced=bal,shaft_ridge=ridge)
json.dump(report,open("/work/final_measurements.json","w"),indent=2)
