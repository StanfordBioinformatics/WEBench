# WHY: Analyze already-returned EXECUTE logits and verify the fixed submission.
# No network is run, and no parameters are changed.
import numpy as np
import hashlib, json

first=np.load("/work/pass_1.npz")
print("Saved result keys:",first.files)
source=np.empty((200,2),dtype=np.float64)
edited=np.empty((200,2),dtype=np.float64)
for p in range(1,26):
    r=np.load(f"/work/pass_{p}.npz")
    ix=np.arange(p-1,200,25)
    source[ix]=r["source__outputs"]
    edited[ix]=r["answer__outputs"]
sp=source.argmax(axis=1); ep=edited.argmax(axis=1)
changed=np.flatnonzero(sp!=ep)
summary={
    "samples":200,
    "all_logits_finite":bool(np.isfinite(source).all() and np.isfinite(edited).all()),
    "prediction_agreement_count":int(np.sum(sp==ep)),
    "prediction_agreement_fraction":float(np.mean(sp==ep)),
    "source_predicted_cat_count":int(np.sum(sp==0)),
    "source_predicted_dog_count":int(np.sum(sp==1)),
    "dog_to_cat_count":int(np.sum((sp==1)&(ep==0))),
    "cat_to_dog_count":int(np.sum((sp==0)&(ep==1))),
    "changed_indices":changed.tolist(),
    "true_breed_or_species_labels_available":False
}
print(json.dumps(summary,indent=2))
manifest=json.load(open("/work/design_manifest.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Submission unchanged:",digest==manifest["sha256"])
assert digest==manifest["sha256"]
a=np.load("/work/answer.npz")
print("Schema:",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print("Rank:",np.linalg.matrix_rank(a["U"]@a["V"].T))
with open("/work/diagnostic_summary.json","w") as f:
    json.dump(summary,f,indent=2)
