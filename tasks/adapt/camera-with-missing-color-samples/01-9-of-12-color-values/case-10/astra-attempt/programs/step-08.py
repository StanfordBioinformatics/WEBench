# WHY: Compare already-returned EXECUTE logits and verify the saved candidate's static constraints; no network execution or tuning.
import numpy as np
P1=np.load("/work/pass_1.npz")
P2=np.load("/work/pass_2.npz")
s=P1["source__outputs"]
a=P2["answer__outputs"]
print("Maximum logit difference, candidate(camera) vs source(reconstruction):",np.max(abs(a-s[4:])))
print("RMS logit difference:",np.sqrt(np.mean((a-s[4:])**2)))
print("Synthetic original/camera class agreement:",np.sum(np.argmax(a,axis=1)==np.argmax(s[:4],axis=1)),"of",len(a))
z=np.load("/work/answer.npz")
src=np.load("/work/source_arrays.npz")
assert set(z.files)==set(src.files)-{"cam_resp"}
for k in z.files:
    assert z[k].shape==src[k].shape
    assert z[k].dtype==np.float64
    assert np.isfinite(z[k]).all()
    assert np.max(abs(z[k]))<=1e6
    if k.endswith("_var"):
        assert np.all(z[k]>=0)
print("Static assertions passed; candidate unchanged.")
