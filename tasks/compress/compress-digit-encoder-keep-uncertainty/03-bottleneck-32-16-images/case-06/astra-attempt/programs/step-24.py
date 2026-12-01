# WHY: Measure latent discrepancies and deterministic reconstruction changes
# from recorded EXECUTE outputs. No networks or optimizers are run.
import numpy as np

def report(label, X, T, GT, Y, G):
    mu,lv = T[:,:8],T[:,8:]
    ms,ls = Y[:,:8],Y[:,8:]
    K = (np.expm1(lv-ls)+(ms-mu)**2*np.exp(-ls)+ls-lv).sum(axis=1)/16
    rt = ((X-GT)**2).sum(axis=1)
    rs = ((X-G)**2).sum(axis=1)
    delta = rs-rt
    print(label)
    print("K: mean, q95, max =", K.mean(),np.quantile(K,.95),K.max())
    print("mean-decode relative reconstruction change =",delta.mean()/rt.mean())
    print("mean-decode difference squared norm =",((G-GT)**2).sum(axis=1).mean())
    print("K values =",K)
    return K,delta

X = np.load("/work/cal.npy")
src = np.load("/work/pass_1.npz")
Y = np.empty((16,16))
G = np.empty((16,64))
for batch in range(4):
    f = np.load(f"/work/pass_{7+batch}.npz")
    for j in range(4):
        i=4*batch+j
        Y[i] = f[f"loo_{i:02d}__outputs"][j]
        G[i] = f[f"loo_{i:02d}__decoded"][j]
kloo,dloo = report("Leave-one-out validation (16 excluded images)",
                   X,src["source__outputs"],src["source__decoded"],Y,G)
all_k = []
all_delta = []
for k in range(4):
    Xs = np.load(f"/work/stress_{k}.npy")
    t = np.load(f"/work/pass_{11+2*k}.npz")
    y = np.load(f"/work/pass_{12+2*k}.npz")
    kval,delta = report(f"Translation stress batch {k}", Xs,
        t["source__outputs"],t["source__decoded"],
        y["answer__outputs"],y["answer__decoded"])
    all_k.append(kval)
    all_delta.append(delta)
K = np.concatenate(all_k)
print("All translation stress KL: mean, q95, max:",
      K.mean(),np.quantile(K,.95),K.max())
np.savez("/work/validation_summary.npz",loo_K=kloo,loo_decode_delta=dloo,
         stress_K=np.stack(all_k),stress_decode_delta=np.stack(all_delta))
f = np.load("/work/answer.npz")
print("Submission shapes/dtypes:",[(k,f[k].shape,str(f[k].dtype)) for k in f.files])
print("Largest factor magnitude:",max(np.abs(f[k]).max() for k in f.files))
