# WHY: Measure weight-only singular spectra, spatial profiles, and bias structure.
import numpy as np
S = np.load("/work/source_weights.npz")
def spectrum(a):
    s = np.linalg.svd(a, compute_uv=False)
    e = np.cumsum(s*s)/(s@s)
    return {"s0": round(float(s[0]),4),
            "r50/90/99": [int(np.searchsorted(e,t)+1) for t in [.5,.9,.99]],
            "first12": np.round(s[:12],3).tolist()}
for i in range(1,7):
    w,b=S[f"conv{i}_w"],S[f"conv{i}_b"]
    print("\nCONV",i, "flattened",spectrum(w.reshape(len(w),-1)))
    print("spatial sum",spectrum(w.sum((2,3))))
    print("spatial energy\n", np.round(np.sqrt((w*w).sum((0,1))),3))
    if i>1:
        beta=b + .4*w.sum((1,2,3))
        print("bias plus .4*row sum quantiles",np.round(np.quantile(beta,[0,.1,.25,.5,.75,.9,1]),3))
    print("bias",np.round(b,2))
for k in ["fc1_w","fc2_w"]:
    print(k,spectrum(S[k]))
print("conv1 channel-summed filters")
print(np.round(S["conv1_w"].sum((2,3)),3))
