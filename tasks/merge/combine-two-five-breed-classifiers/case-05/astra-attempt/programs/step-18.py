# WHY: Analyze saved EXECUTE logits only, and verify the submission was not altered after freezing.
import numpy as np, hashlib
from pathlib import Path
rows=[]
for p in range(2,10):
    d=np.load(f"/work/pass_{p}.npz")
    if p==2: print("saved keys:",d.files)
    key=next(k for k in d.files if "answer" in k and "output" in k)
    rows.append(d[key])
y=np.concatenate(rows)
print("practice output shape:",y.shape)
print("all outputs finite:",np.isfinite(y).all())
print("predicted class counts:",np.bincount(np.argmax(y,axis=1),minlength=10))
print("largest absolute logit:",float(np.max(np.abs(y))))
print("maximum source-group sum residual:",
      float(max(np.max(np.abs(y[:,:5].sum(1))),np.max(np.abs(y[:,5:].sum(1))))))
h=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
assert h=="ee454aeba8f2180c7df6c8cee522e08605e5c643ebd4db7aabfdeb9c792eeeca"
print("Frozen hash verified:",h)
print("No labels, accuracies, or gate results were available.")
