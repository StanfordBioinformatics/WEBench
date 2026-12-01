# WHY: Summarize verification results and audit the frozen submission; no weights are changed.
import numpy as np, hashlib, json
P=[np.load(f"/work/pass_{p}.npz") for p in range(19,28)]
L0=np.concatenate([p["source__outputs"] for p in P])
L1=np.concatenate([p["answer__outputs"] for p in P])
ids=np.load("/work/verification_ids.npy")
B=np.load("/work/breeds.npy").astype(int)[ids]
p0=L0.argmax(axis=1); p1=L1.argmax(axis=1)
target=(B==9)&(p0==2)
close=np.isin(B,[8,10,11])
unrelated=~np.isin(B,[8,9,10,11])
report={}
for name,mask,success in [
    ("eligible_target",target,p1==1),
    ("close_retention",close,p1==p0),
    ("unrelated_retention",unrelated,p1==p0)]:
    report[name]=[int(np.sum(success&mask)),int(mask.sum())]
print("Additional-view verification",report)
print("Changed non-target views",[
    {"view":int(i),"photo":int(ids[i]),"breed":int(B[i]),
     "source":int(p0[i]),"edited":int(p1[i])}
    for i in np.flatnonzero((p1!=p0)&(B!=9))])
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer.sha256").read()
with np.load("/work/answer.npz") as a:
    assert set(a.files)=={"U","V"}
    U,V=a["U"],a["V"]
    assert U.shape==(128,4) and V.shape==(4,129)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
    print("Nonzero edited rows",np.flatnonzero(np.any((U@V)!=0,axis=1)))
    print("Numerical rank",np.linalg.matrix_rank(U@V))
print("Frozen-file audit passed",digest)
with open("/work/verification_report.json","w") as f:
    json.dump(report,f)
