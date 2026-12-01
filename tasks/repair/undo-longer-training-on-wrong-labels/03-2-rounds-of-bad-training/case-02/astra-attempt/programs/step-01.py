# WHY: Inspect supplied head weights, label mapping, and spectra for evidence of structured fine-tuning drift.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
np.savez("/work/source_head.npz", A=A,a=a,B=B,b=b,M=W["mislabel_matrix"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name,x in [("A",A),("a",a),("B",B),("b",b)]:
    print(name, x.shape, "range", (x.min(),x.max()), "mean/std", (x.mean(),x.std()), "norm", np.linalg.norm(x))
    if x.ndim==2:
        print("singular",np.linalg.svd(x,compute_uv=False)[:30])
print("label map\n",W["mislabel_matrix"])
print("B row means",B.mean(1))
print("B row std",B.std(1))
print("B row norms",np.linalg.norm(B,axis=1))
print("b",b)
print("B Gram\n",B@B.T)
print("A row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A column mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("a",a)
