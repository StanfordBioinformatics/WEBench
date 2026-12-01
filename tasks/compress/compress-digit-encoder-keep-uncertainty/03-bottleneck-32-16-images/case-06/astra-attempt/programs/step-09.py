# WHY: Analyze only outputs already returned by EXECUTE; no network evaluation
# or weight fitting occurs here.
import numpy as np
X = np.load("/work/cal.npy")
base = np.load("/work/pass_1.npz")
print("Saved reference keys:", base.files)
T = base["source__outputs"]
GT = base["source__decoded"]
mu, lv = T[:,:8], T[:,8:]
RT = np.sum((X-GT)**2, axis=1)
print("Source mean range by coordinate:", np.min(mu,axis=0), np.max(mu,axis=0))
print("Source logvar mean by coordinate:", lv.mean(axis=0))
print("Source mean-decode squared error:", RT.mean())
for i, name in [(2,"mean_preserving"), (3,"input_weighted"),
                (4,"head_weighted"), (5,"gate_weighted"), (6,"plain_svd")]:
    f = np.load(f"/work/pass_{i}.npz")
    Y = f[name+"__outputs"]
    G = f[name+"__decoded"]
    ms, ls = Y[:,:8], Y[:,8:]
    K = np.sum(np.expm1(lv-ls) + (ms-mu)**2*np.exp(-ls) + ls-lv, axis=1)/16
    RS = np.sum((X-G)**2, axis=1)
    print("\n", name)
    print("K mean / max / 95% quantile:", K.mean(), K.max(), np.quantile(K,.95))
    print("K per image:", K)
    print("mu RMSE, logvar RMSE:", np.sqrt(np.mean((ms-mu)**2)),
          np.sqrt(np.mean((ls-lv)**2)))
    print("mean-decode difference squared norm:", np.mean(np.sum((G-GT)**2,axis=1)))
    print("relative mean-decode reconstruction change:", (RS-RT).mean()/RT.mean())
