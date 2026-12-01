# WHY: Report final EXECUTE diagnostics and verify file properties without modifying weights.
import numpy as np
import hashlib
R=np.load("/work/pass_3.npz")
for gi,s in enumerate(("A","B")):
    y=R[s+"__outputs"]
    z=R["answer__outputs"][:,8*gi:8*gi+8]
    e=(z-z.mean(axis=1,keepdims=True))-(y-y.mean(axis=1,keepdims=True))
    print(s,"argmax agreements",int(np.sum(y.argmax(axis=1)==z.argmax(axis=1))),"/",len(y),
          "centered-logit RMS",float(np.sqrt(np.mean(e*e))),
          "maximum error",float(np.abs(e).max()))
A=np.load("/work/answer.npz")
print("Tensor count",len(A.files),"all float64",all(A[k].dtype==np.float64 for k in A.files),
      "all finite",all(np.isfinite(A[k]).all() for k in A.files),
      "maximum magnitude",max(float(np.abs(A[k]).max()) for k in A.files))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
