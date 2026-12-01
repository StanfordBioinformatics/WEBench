# WHY: Construct a fixed, weight-only exception-vote transfer, padded to the required rank-4 schema.
import numpy as np, json, hashlib
S=np.load("/work/source_weights.npz")
A=S["fc1_w"]; b=S["fc1_b"]
B=np.column_stack((A,b))
d=S["fc2_w"][1]-S["fc2_w"][0]
dog=np.flatnonzero(d>.1); cat=np.flatnonzero(d<-.1)
X=A-A.mean(axis=1,keepdims=True)
cn=np.average(X[cat],axis=0,weights=-d[cat]); cn/=np.linalg.norm(cn)
dn=np.average(X[dog],axis=0,weights=d[dog]); dn/=np.linalg.norm(dn)
score=d*(X@cn-X@dn)/np.linalg.norm(X,axis=1)
j=int(dog[np.argmax(score[dog])])
r=int(np.flatnonzero(d<0)[np.argmin(abs(d[d<0]))])
# Match the detector's incoming-weight scale to the aggregate dog-voting head.
p=np.maximum(d,0)@A
gain=float(np.linalg.norm(p)/np.linalg.norm(A[j]))
scale=gain/(-d[r])
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
U[r,0]=1.0
V[:,0]=scale*B[j]-B[r]
np.savez("/work/answer.npz",U=U,V=V)
meta=dict(detector=j,recipient=r,gain=gain,scale=float(scale),
          old_detector_coefficient=float(d[j]),
          effective_detector_coefficient=float(d[j]-gain),
          sha256=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/design.json","w") as f: json.dump(meta,f,indent=2)
print(meta)
print("factor shapes",U.shape,V.shape,"rank",np.linalg.matrix_rank(U@V.T))
print("max factor magnitude",max(abs(U).max(),abs(V).max()))
print("coefficient reconstruction error",
      np.max(abs(B[r]+U[r]@V.T-scale*B[j])))
