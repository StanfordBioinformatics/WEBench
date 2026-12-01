# WHY: Analyze the completed smoke test only; do not change or select weights.
import numpy as np, hashlib
R=np.load("/work/pass_1.npz")
print("Saved result arrays:",R.files)
s=R["source__outputs"]
l=R["local_fold__outputs"]
a=R["answer__outputs"]
print("Maximum affine-fold logit discrepancy:",
      np.max(np.abs(s[[0,2]]-l[[1,3]])))
print("Final candidate camera-input logits all finite:",
      np.isfinite(a[[1,3]]).all())
with open("/work/answer.npz","rb") as f:
    print("Submission SHA256:",hashlib.sha256(f.read()).hexdigest())
