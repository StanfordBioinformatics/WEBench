# WHY: Analyze saved EXECUTE results without fitting, verify the frozen file, and bound outputs over the allowed input domain.
import numpy as np, hashlib, json
from pathlib import Path
runs=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
print("saved result keys:",runs[0].files)
A=np.concatenate([r["source_a__outputs"] for r in runs])
B=np.concatenate([r["source_b__outputs"] for r in runs])
C=np.concatenate([r["answer__outputs"] for r in runs])
Ac=A-A.mean(1,keepdims=True)
Bc=B-B.mean(1,keepdims=True)
reference=np.concatenate([Ac,Bc],axis=1)
summary={
    "practice_photos":len(C),
    "all_outputs_finite":bool(np.isfinite(C).all()),
    "within_A_argmax_agreement":float(np.mean(C[:,:5].argmax(1)==A.argmax(1))),
    "within_B_argmax_agreement":float(np.mean(C[:,5:].argmax(1)==B.argmax(1))),
    "centered_source_concatenation_argmax_agreement":float(np.mean(C.argmax(1)==reference.argmax(1))),
    "merged_winner_counts":np.bincount(C.argmax(1),minlength=10).tolist(),
    "max_absolute_practice_logit":float(np.abs(C).max()),
    "accuracy":"Unknown: practice labels are not supplied."
}
print(json.dumps(summary,indent=2))
frozen=json.loads(Path("/work/frozen_design.json").read_text())
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
assert digest==frozen["sha256"]
print("Frozen SHA256 unchanged:",digest)

# Interval upper bounds valid for every input with |x| <= 100.
# These are bounds over the whole input domain, not activations for a chosen input.
N=np.load("/work/answer.npz")
upper=np.full(3,100.)
bounds={}
for layer in ("c1","c2","c3"):
    kernel_abs_sum=np.abs(N[layer+"_W"]).sum((2,3))
    upper=(kernel_abs_sum@upper+np.abs(N[layer+"_b"]))*1.00000001
    bounds[layer]=float(upper.max())
upper=np.repeat(upper,16)
for layer in ("f1","f2"):
    upper=(np.abs(N[layer+"_W"])@upper+np.abs(N[layer+"_b"]))*1.00000001
    bounds[layer]=float(upper.max())
assert np.isfinite(upper).all()
print("Conservative domain-wide absolute bounds:",bounds)
Path("/work/diagnostic_summary.json").write_text(json.dumps({"practice":summary,"bounds":bounds,"sha256":digest},indent=2))
