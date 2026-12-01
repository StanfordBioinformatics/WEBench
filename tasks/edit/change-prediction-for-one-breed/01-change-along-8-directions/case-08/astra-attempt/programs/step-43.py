# WHY: Audit measured robustness results and submission integrity; no network execution or weight adjustment.
import numpy as np, hashlib, json
s=np.load("/work/source_measurements.npz")
breeds=np.tile(s["breeds"],2)
ps=[np.load(f"/work/pass_{i}.npz") for i in range(28,37)]
ys=np.concatenate([p["source__outputs"] for p in ps])
ye=np.concatenate([p["answer__outputs"] for p in ps])
p0=ys.argmax(1); p1=ye.argmax(1)
target=breeds==15
eligible=target&(p0==3)
close=(breeds>=12)&(breeds<=14)
unrelated=breeds<12
report={
    "augmentation_target_output_1":[int((p1[target]==1).sum()),int(target.sum())],
    "augmentation_eligible_target_success":[int((p1[eligible]==1).sum()),int(eligible.sum())],
    "augmentation_close_retention":[int((p0[close]==p1[close]).sum()),int(close.sum())],
    "augmentation_unrelated_retention":[int((p0[unrelated]==p1[unrelated]).sum()),int(unrelated.sum())]
}
print(json.dumps(report,indent=2))
for i in np.where((~target)&(p0!=p1))[0]:
    print("Non-target change: view",i//36,"example",i%36,"breed",breeds[i],
          "prediction",p0[i],"->",p1[i])
f=np.load("/work/answer.npz")
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,8) and f["V"].shape==(8,129)
assert f["U"].dtype==np.float64 and f["V"].dtype==np.float64
assert all(np.isfinite(f[k]).all() and np.abs(f[k]).max()<=1e6 for k in f.files)
print("Update rank:",np.linalg.matrix_rank(f["U"]@f["V"]))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer.sha256").read()
print("Submission unchanged:",digest)
open("/work/validation_report.json","w").write(json.dumps(report,indent=2))
