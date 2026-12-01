# WHY: Analyze EXECUTE results only and prepare input files; no weights are fitted or network computations performed.
import numpy as np, hashlib, json
R=np.load("/work/pass_1.npz")
print("Result keys:",R.files)
y=R["source__outputs"]; yh=R["answer__outputs"]
err=np.sqrt(np.mean((yh-y)**2,axis=1))
print("Pass 1 logit RMS:",np.sqrt(np.mean(err**2)))
print("Pass 1 per-vector relative errors:",err/2.6455384546558784)
print("Pass 1 class agreement:",np.sum(np.argmax(y,axis=1)==np.argmax(yh,axis=1)),"/ 8")
J=json.load(open("/work/design.json"))
for key in ("positive_linear","negative_linear"):
    ix=J[key]; H=R["source__hidden"][:,ix]
    print(key,"indices:",ix,"observed minima:",H.min(axis=0),"maxima:",H.max(axis=0))
print("Candidate SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
D=np.load("/work/source_arrays.npz")
order=np.load("/work/probe_order.npy")
for k in range(32,50):
    np.save(f"/work/probe_{k:02d}.npy",D["calibration"][order[8*k:8*k+8]])
