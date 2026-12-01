# WHY: Analyze only outputs and activations returned by EXECUTE; do not evaluate or modify either network.
import numpy as np
r=np.load("/work/pass_1.npz")
print("saved keys:",r.files)
ys=r["source__outputs"]; yt=r["answer__outputs"]
err=np.sqrt(np.mean((yt-ys)**2,axis=1))
print("per-vector logit RMS errors:",err)
print("relative RMS:",np.sqrt(np.mean(err**2))/3.0045987948590565)
print("class matches:",np.argmax(ys,axis=1)==np.argmax(yt,axis=1))
ids=np.load("/work/design_metadata.npz")["linearized"]
h=r["source__hidden"]
print("minimum observed preactivations of replaced units:",dict(zip(ids.tolist(),h[:,ids].min(axis=0).tolist())))
