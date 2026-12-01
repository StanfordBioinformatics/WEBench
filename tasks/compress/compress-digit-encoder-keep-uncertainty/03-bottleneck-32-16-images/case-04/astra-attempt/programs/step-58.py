# WHY: Summarize saved final evaluations and verify the staged answer; no network execution or fitting.
import numpy as np, json, hashlib
X=np.load("/work/robust_affine.npy")
T=np.load("/work/pass_44.npz")
t=T["source__outputs"]; mu,l=t[:,:8],t[:,8:]
yt=T["source__decoded"]; rt=np.sum((X-yt)**2,axis=1)
records=[]
print("Affine source deterministic reconstruction:",rt.mean())
print("name                meanK     maxK      q95K     det_ratio")
for p in range(45,51):
    F=np.load(f"/work/pass_{p}.npz")
    key=next(k for k in F.files if k.endswith("__outputs"))
    name=key[:-9]; s=F[key]; ms,ls=s[:,:8],s[:,8:]
    ys=F[name+"__decoded"]
    k=np.sum(np.exp(l-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-l,axis=1)/16
    dr=np.sum((X-ys)**2,axis=1)-rt
    rec=dict(name=name,pass_id=p,meanK=float(k.mean()),maxK=float(k.max()),
             q95K=float(np.quantile(k,.95)),det_ratio=float(dr.mean()/rt.mean()))
    records.append(rec)
    print(f'{name:20s} {k.mean():.6f}  {k.max():.6f}  {np.quantile(k,.95):.6f}  {dr.mean()/rt.mean():+.6f}')
with open("/work/affine_comparison.json","w") as f:json.dump(records,f,indent=2)
F=np.load("/work/answer.npz")
G=np.load("/work/candidates/h50_a1.npz")
assert set(F.files)=={"U","V"}
assert F["U"].shape==(128,32) and F["V"].shape==(32,64)
for key in F.files:
    assert F[key].dtype==np.float64
    assert np.isfinite(F[key]).all() and np.abs(F[key]).max()<=1e6
    assert np.array_equal(F[key],G[key])
print("Staged factors exactly match h50_a1.")
print("Product numerical rank:",np.linalg.matrix_rank(F["U"]@F["V"]))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
