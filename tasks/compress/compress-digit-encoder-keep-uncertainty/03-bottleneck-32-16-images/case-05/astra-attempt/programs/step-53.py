# WHY: Summarize final EXECUTE comparisons of unchanged candidates; no network evaluation or fitting.
import numpy as np
names=["spatial","geometry","decoder"]
collected={n:[] for n in names}
for mode,start in enumerate([32,36,40,44],1):
    X=np.load(f"/work/native_{mode}.npy")
    T=np.load(f"/work/pass_{start}.npz")
    t=T["source__outputs"]
    rt=((X-T["source__decoded"])**2).sum(1)
    print(f"\nnative_{mode}: source deterministic SSE {rt.mean():.6f}")
    for offset,name in enumerate(names,1):
        S=np.load(f"/work/pass_{start+offset}.npz")
        s=S[name+"__outputs"]
        dl=s[:,8:]-t[:,8:]
        dm=s[:,:8]-t[:,:8]
        k=(np.expm1(-dl)+dm**2*np.exp(-s[:,8:])+dl).sum(1)/16
        diff=((X-S[name+"__decoded"])**2).sum(1)-rt
        collected[name].append((k,diff,rt))
        print(f"{name:10s} mean K {k.mean():.6f}; p95 {np.quantile(k,.95):.6f}; "
              f"max {k.max():.6f}; deterministic relative delta {diff.mean()/rt.mean():+.6f}")
print("\nPooled descriptive results on the 64 transformed inputs:")
for name in names:
    k,diff,rt=[np.concatenate([row[j] for row in collected[name]]) for j in range(3)]
    print(f"{name:10s} mean K {k.mean():.6f}; p95 {np.quantile(k,.95):.6f}; "
          f"p97 {np.quantile(k,.97):.6f}; max {k.max():.6f}; "
          f"deterministic relative delta {diff.mean()/rt.mean():+.6f}")
np.savez("/work/final_comparison.npz",
         **{name+"__"+metric:np.concatenate([row[j] for row in collected[name]])
            for name in names for j,metric in enumerate(["K","detdiff","source_detloss"])})
