# WHY: Inspect only supplied weights to characterize the stated row-constant fault.
import numpy as np
print("keys", list(W.keys()))
for name in W:
    a = np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "mean/std/min/max", np.mean(a), np.std(a), np.min(a), np.max(a))
for k in (1, 2):
    a = np.asarray(W[f"fc{k}_w"], dtype=np.float64)
    b = np.asarray(W[f"fc{k}_b"], dtype=np.float64)
    m = a.mean(axis=1)
    c = a-m[:,None]
    print(f"\nfc{k} row-mean summary", np.quantile(m,[0,.05,.25,.5,.75,.95,1]))
    print("bias summary", np.quantile(b,[0,.05,.25,.5,.75,.95,1]))
    print("centered row-std summary", np.quantile(c.std(axis=1),[0,.05,.25,.5,.75,.95,1]))
    print("singular values", np.linalg.svd(a,compute_uv=False)[:24])
    print("centered singular values", np.linalg.svd(c,compute_uv=False)[:24])
    print("corr row mean/bias", np.corrcoef(m,b)[0,1])
    if k == 2:
        print("row  mean     median    std    centered-std   bias")
        for j in range(a.shape[0]):
            print(j, m[j], np.median(a[j]), a[j].std(), c[j].std(), b[j])
print("mislabel matrix\n",W["mislabel_matrix"])
np.savez("/work/weights.npz", **{n:np.asarray(W[n]) for n in W})
