# WHY: Summarize saved EXECUTE outputs and verify file integrity; do not evaluate a network or modify the answer.
import numpy as np, json, hashlib
source=[]; edited=[]
for p in range(1,26):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1:
        print("saved output keys:",z.files)
    source.append(z["source__outputs"])
    edited.append(z["answer__outputs"])
source=np.concatenate(source)
edited=np.concatenate(edited)
assert source.shape==edited.shape==(200,2)
sp=np.argmax(source,axis=1)
ep=np.argmax(edited,axis=1)
changed=np.flatnonzero(sp!=ep)
meta=json.load(open("/work/design.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==meta["sha256"]
report={
    "execute_passes":list(range(1,26)),
    "practice_samples":200,
    "agreement_count":int(np.sum(sp==ep)),
    "agreement_fraction":float(np.mean(sp==ep)),
    "changed_indices":changed.tolist(),
    "dog_to_cat_changes":int(np.sum((sp==1)&(ep==0))),
    "cat_to_dog_changes":int(np.sum((sp==0)&(ep==1))),
    "source_prediction_counts":np.bincount(sp,minlength=2).tolist(),
    "finite_outputs":bool(np.isfinite(source).all() and np.isfinite(edited).all()),
    "answer_unchanged_since_construction":True,
    "true_breed_and_species_metrics":"not measurable from these unlabelled outputs"
}
print(json.dumps(report,indent=2))
with open("/work/measurement_report.json","w") as f:
    json.dump(report,f,indent=2)
