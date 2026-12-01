# WHY: Analyze saved EXECUTE results only; do not run a network or alter the factors.
import numpy as np
X = np.load("/work/source_arrays.npz")["X_cal"]
passes = [np.load(f"/work/pass_{i}.npz") for i in range(1, 9)]
T = np.concatenate([p["source__outputs"] for p in passes])
S = np.concatenate([p["answer__outputs"] for p in passes])
DT = np.concatenate([p["source__decoded"] for p in passes])
DS = np.concatenate([p["answer__decoded"] for p in passes])
mu, logv = T[:, :8], T[:, 8:]
mus, logvs = S[:, :8], S[:, 8:]

dl = logv - logvs
K = np.sum(np.expm1(dl) - dl + (mus-mu)**2*np.exp(-logvs), axis=1)/16
RT = np.sum((DT-X)**2, axis=1)
RS = np.sum((DS-X)**2, axis=1)
delta = RS-RT

def ci_mean(v):
    m = np.mean(v)
    h = 1.96*np.std(v, ddof=1)/np.sqrt(len(v))
    return m, m-h, m+h

print("Calibration n:", len(K))
print("KL mean and normal 95% interval:", ci_mean(K))
print("KL quantiles [0, .5, .9, .95, .9683, 1]:",
      np.quantile(K, [0, .5, .9, .95, 581/600, 1]))
print("Mean errors RMS by latent coordinate:", np.sqrt(np.mean((mus-mu)**2, axis=0)))
print("Logvar errors RMS by latent coordinate:", np.sqrt(np.mean((logvs-logv)**2, axis=0)))
print("Source logvar averages:", logv.mean(axis=0))
print("Deterministic reconstruction source MSE:", RT.mean())
print("Deterministic reconstruction relative change and 95% interval:",
      np.array(ci_mean(delta))/RT.mean())
print("Squared decoded difference, mean / max:",
      np.mean(np.sum((DS-DT)**2,axis=1)), np.max(np.sum((DS-DT)**2,axis=1)))
np.savez("/work/calibration_diagnostics.npz", K=K, RT=RT, RS=RS,
         source_outputs=T, candidate_outputs=S)
