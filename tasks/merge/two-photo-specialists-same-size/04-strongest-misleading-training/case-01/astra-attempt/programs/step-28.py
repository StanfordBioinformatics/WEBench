# WHY: Report saved diagnostic measurements and final artifact integrity; no weight changes.
import numpy as np, hashlib
from pathlib import Path
src=np.load("/work/pass_1.npz")
out=np.load("/work/pass_5.npz")["answer__outputs"]
for p,off in [("A",0),("B",8)]:
    a=src[p+"__outputs"];b=out[:,off:off+8]
    ac=a-a.mean(1,keepdims=True);bc=b-b.mean(1,keepdims=True)
    print(p,"diagnostic argmax agreement",int(np.sum(a.argmax(1)==b.argmax(1))),"/",len(a))
    print(p,"per-image centered logit RMS error",np.round(np.sqrt(np.mean((ac-bc)**2,axis=1)),6))
f=Path("/work/answer.npz")
z=np.load(f)
print("tensors",len(z.files),"all finite float64",
      all(z[k].dtype==np.float64 and np.isfinite(z[k]).all() for k in z.files))
print("maximum magnitude",max(np.max(np.abs(z[k])) for k in z.files))
print("SHA256",hashlib.sha256(f.read_bytes()).hexdigest())
