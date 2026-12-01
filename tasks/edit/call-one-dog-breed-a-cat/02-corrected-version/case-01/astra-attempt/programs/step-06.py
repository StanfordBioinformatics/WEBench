# WHY: Construct a fixed rank-4 branch-inversion edit solely from weight geometry.
import numpy as np, json, hashlib
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; b=W["fc1_b"]
B=np.column_stack((A,b))
d=W["fc2_w"][1]-W["fc2_w"][0]
F=W["conv6_w"].reshape(128,-1)
K=F@F.T
H=A@K@A.T
align=(H@d)/(np.sqrt(np.diag(H))*np.sqrt(d@H@d))
eligible=np.flatnonzero(d >= np.median(d[d>0]))
j=int(eligible[np.argmin(align[eligible])])
impact=np.abs(d)*np.linalg.norm(B,axis=1)
catids=np.flatnonzero(d<0)
receivers=catids[np.argsort(impact[catids])[:3]]
assert j==4
scale=float(np.linalg.norm(A[j]))
thresholds=scale*np.arange(3,dtype=np.float64)
gain=2.0
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
U[j,0]=1.0
V[:,0]=-B[j]
for col,(r,t) in enumerate(zip(receivers,thresholds),start=1):
    r=int(r)
    target=B[j].copy()
    target[-1]-=t
    target*=gain*d[j]/(-d[r])
    U[r,col]=1.0
    V[:,col]=target-B[r]
np.savez("/work/answer.npz",U=U,V=V)
delta=U@V.T
rank=int(np.linalg.matrix_rank(delta))
assert rank==4 and np.isfinite(U).all() and np.isfinite(V).all()
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
metadata={
    "design":"fixed, weight-only, three-hinge inversion of a dog-head outlier",
    "detector":j,
    "receivers":receivers.tolist(),
    "thresholds":thresholds.tolist(),
    "gain_per_copy":gain,
    "actual_rank":rank,
    "sha256":digest,
    "precommitted_no_behavior_based_tuning":True,
    "pug_semantic_association":"unverified heuristic"
}
with open("/work/design.json","w") as f:
    json.dump(metadata,f,indent=2)
print(json.dumps(metadata,indent=2))
print("changed rows:",np.flatnonzero(np.any(delta!=0,axis=1)).tolist())
print("factor max magnitudes:",float(np.max(np.abs(U))),float(np.max(np.abs(V))))
