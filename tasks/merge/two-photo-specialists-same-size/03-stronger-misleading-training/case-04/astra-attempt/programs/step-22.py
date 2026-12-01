# WHY: Summarize final EXECUTE diagnostics and verify file integrity without changing weights.
import numpy as np, hashlib
runs=[np.load(f"/work/pass_{i}.npz") for i in range(3,7)]
for n,s in enumerate(["A","B"]):
    ref=np.concatenate([p[s+"__outputs"] for p in runs])
    got=np.concatenate([p["answer__outputs"][:,n*8:(n+1)*8] for p in runs])
    e=(got-got.mean(1,keepdims=True))-(ref-ref.mean(1,keepdims=True))
    same=ref.argmax(1)==got.argmax(1)
    print(s,"synthetic agreement",int(same.sum()),"/",len(same),
          "disagreements",np.where(~same)[0].tolist(),
          "centered RMSE",float(np.sqrt(np.mean(e**2))),
          "per-image max-error quantiles",np.quantile(np.max(np.abs(e),axis=1),[0,.5,.9,1]))
a=np.load("/work/answer.npz"); w=np.load("/work/source_weights.npz")
for name in a.files:
    x=a[name]
    assert x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
    print(name,x.shape)
for layer in range(1,6):
    for suffix in ["w","b"]:
        name=f"conv{layer}_{suffix}"
        assert np.array_equal(a[name],w["base_"+name])
assert np.array_equal(a["attn_q"],w["base_attn_q"])
print("Shared trunk unchanged; all entries satisfy numeric constraints.")
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
