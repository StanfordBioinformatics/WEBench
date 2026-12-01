# WHY: Analyze outputs and activations returned by EXECUTE Pass 1, without any new network evaluation.
import numpy as np
r=np.load("/work/pass_1.npz")
print("Returned keys:",r.files)
y=r["source__outputs"]; yh=r["answer__outputs"]
err=np.sqrt(np.mean((yh-y)**2,axis=1)); N=2.46139150146327
print("Per-vector relative RMS errors:",err/N)
print("Relative RMS:",np.sqrt(np.mean(err**2))/N)
print("Largest absolute logit error:",np.max(np.abs(yh-y)))
print("Class matches:",(y.argmax(1)==yh.argmax(1)).tolist())
d=np.load("/work/design.npz")
h=r["source__hidden"]
for label in ["active","inactive"]:
    ix=d[label]
    print(label,"indices",ix.tolist())
    print("Observed hidden minima:",h[:,ix].min(0))
    print("Observed hidden maxima:",h[:,ix].max(0))
