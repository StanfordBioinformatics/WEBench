# WHY: Analyze already-returned EXECUTE logits and verify the answer was not altered after diagnostics.
import numpy as np, hashlib, json
from pathlib import Path
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
print("Pass files:",p1.files,p2.files)
a=np.asarray(p1["source__outputs"])
b=np.asarray(p2["answer__outputs"])
matches=np.argmax(a,axis=-1)==np.argmax(b,axis=-1)
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
assert digest==Path("/work/frozen_answer.sha256").read_text().strip()
assert np.isfinite(a).all() and np.isfinite(b).all()
print("Diagnostic agreement:",int(matches.sum()),"/",len(matches))
print("Source predictions:",np.argmax(a,axis=-1))
print("Candidate predictions:",np.argmax(b,axis=-1))
print("Maximum absolute diagnostic logit:",float(np.abs(b).max()))
print("Submission unchanged:",digest)
d=np.load("/work/final_design_details.npz")
print("c4 nonlinear units:",int(d["nonlinear_c4_count"]))
print("f1 head/conv6/affine units:",int(d["dense_head_count"]),int(d["dense_conv6_count"]),10)
Path("/work/diagnostic_report.json").write_text(json.dumps({
    "source_pass":1,"candidate_pass":2,
    "synthetic_matches":int(matches.sum()),"synthetic_count":len(matches),
    "finite_outputs":True,"submission_sha256":digest,
    "private_photo_agreement":"not measured"
},indent=2))
