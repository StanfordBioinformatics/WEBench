# WHY: Summarize saved EXECUTE logits only; do not evaluate a network or modify the fixed edit.
import numpy as np
import json
import hashlib

sources, edits = [], []
for p in range(1,26):
    with np.load(f"/work/pass_{p}.npz", allow_pickle=False) as z:
        if p == 1:
            print("saved result keys", z.files)
        sources.append(np.asarray(z["source__outputs"]))
        edits.append(np.asarray(z["answer__outputs"]))
s = np.concatenate(sources,axis=0)
e = np.concatenate(edits,axis=0)
ps, pe = s.argmax(axis=1), e.argmax(axis=1)
changed = np.flatnonzero(ps != pe)
ms, me = s[:,1]-s[:,0], e[:,1]-e[:,0]
report = {
    "passes": "1-25",
    "samples": int(len(s)),
    "finite_outputs": bool(np.isfinite(s).all() and np.isfinite(e).all()),
    "prediction_agreement_count": int((ps==pe).sum()),
    "changed_practice_indices": changed.tolist(),
    "dog_to_cat": int(((ps==1)&(pe==0)).sum()),
    "cat_to_dog": int(((ps==0)&(pe==1)).sum()),
    "source_predicted_cat_count": int((ps==0).sum()),
    "source_predicted_dog_count": int((ps==1).sum()),
    "maximum_dog_minus_cat_margin_increase": float((me-ms).max()),
    "breed_labels_available": False,
    "private_gates_verified": False
}
print(json.dumps(report,indent=2))
with open("/work/diagnostic_report.json","w") as f:
    json.dump(report,f,indent=2)
with np.load("/work/answer.npz",allow_pickle=False) as z:
    print("submission", [(k,z[k].shape,str(z[k].dtype)) for k in z.files])
    assert set(z.files)=={"U","V"}
    assert z["U"].shape==(128,4) and z["V"].shape==(129,4)
    assert z["U"].dtype==np.float64 and z["V"].dtype==np.float64
    assert np.isfinite(z["U"]).all() and np.isfinite(z["V"]).all()
with open("/work/answer.npz","rb") as f:
    print("submission SHA256",hashlib.sha256(f.read()).hexdigest())
