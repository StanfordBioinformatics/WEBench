# WHY: Summarize EXECUTE outputs with the fixed, predeclared statistic; no model, probe, or score rule is fitted.
import numpy as np, json, hashlib
with open("/work/probe_design.json") as f:
    design=json.load(f)
names=design["names"]
P=np.zeros(14,dtype=np.float64)
s=np.zeros(14,dtype=np.float64)
all_g=np.zeros((14,8,128),dtype=np.float64)
for k,pair in enumerate(design["pairs"]):
    with np.load(f"/work/pass_{k+1}.npz") as z:
        g=np.asarray(z["source__outputs"],dtype=np.float64)
    assert g.shape==(16,128) and np.isfinite(g).all()
    for pos,j in enumerate(pair):
        all_g[j]=g[pos*8:(pos+1)*8]
        P[j]=np.log1p(np.linalg.norm(all_g[j],axis=1)).mean()
    a,b=pair
    s[a]=P[b]-P[a]
    s[b]=P[a]-P[b]
    differences=np.log1p(np.linalg.norm(all_g[b],axis=1))-np.log1p(np.linalg.norm(all_g[a],axis=1))
    print(f"{names[a]} vs {names[b]}: presence {P[a]:.6f}, {P[b]:.6f}; s[first]={s[a]:+.6f}")
    print("  Paired-variant differences:",np.round(differences,5))
order=np.lexsort((np.arange(14),-s))
print("\nAbsence-score ranking:")
for j in order:
    print(int(j),names[j],float(s[j]))
top=order[:4]
assert len({next(k for k,p in enumerate(design["pairs"]) if int(j) in p) for j in top})==4
for entry in design["manifest"]:
    assert hashlib.sha256(open(entry["file"],"rb").read()).hexdigest()==entry["sha256"]
with np.load("/work/source_weights.npz") as original:
    assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert s.shape==(14,) and s.dtype==np.float64 and np.isfinite(s).all()
np.savez("/work/answer.npz",s=s)
np.savez("/work/probe_summary.npz",presence=P,features=all_g,scores=s)
print("\nSelected absent breeds:",[names[j] for j in top])
print("Source arrays unchanged; fixed input hashes verified.")
