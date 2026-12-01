# WHY: Measure the fixed candidate against EXECUTE results and record its hash;
# these diagnostics do not modify or fit any weights.
import numpy as np, hashlib, json
s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
ys, yt = s["source__outputs"], t["answer__outputs"]
e = yt-ys
print("agreement:",np.mean(ys.argmax(1)==yt.argmax(1)))
print("relative logit RMSE:",np.linalg.norm(e)/np.linalg.norm(ys))
print("max absolute logit error:",np.max(np.abs(e)))
print("feature-max RMSE:",np.sqrt(np.mean((t["answer__feature_max"]-s["source__feature_max"])**2)))
sha = hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("frozen candidate SHA256:",sha)
json.dump({"sha256":sha, "design":"eight-harmonic analytic Fourier; margin 1.25"},
          open("/work/frozen_candidate.json","w"))
np.savez("/work/validation_0_15.npz", source=ys, target=yt)
