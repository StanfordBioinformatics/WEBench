# WHY: Build positive-semidefinite, weight-derived covariance proxies for analytic weighted SVD.
import numpy as np
s = np.load("/work/source_arrays.npz")
m = np.load("/work/moments.npz")
mean, C = m["mean"], m["C"]
S = C - np.outer(mean,mean)
D1,D2 = s["D1"],s["D2"]
G = D1 @ D1.T
sd = np.sqrt(np.diag(G))
outer = np.outer(sd,sd)
corr = np.clip(G / outer,-1,1)
# Centered arc-cosine Gram kernel: a closed-form PSD function of decoder weights.
K = outer/(2*np.pi)*(np.sqrt(np.maximum(0,1-corr*corr))+
                      (np.pi-np.arccos(corr))*corr-1)
P = D2 @ K @ D2.T
P = (P+P.T)/2
P *= np.trace(S)/np.trace(P)
G2 = D2 @ D2.T
G2 *= np.trace(S)/np.trace(G2)
print("Centered calibration covariance trace:", np.trace(S))
print("Decoder-kernel proxy diagonal:\n",np.diag(P).reshape(8,8).round(4))
print("Calibration variance:\n",np.diag(S).reshape(8,8).round(4))
for name, mat in [("calibration", S), ("decoder_gram",G2),("decoder_kernel",P)]:
    ev=np.linalg.eigvalsh(mat)[::-1]
    print(name,"top eigenvalues",np.round(ev[:16],5),
          "tail32",ev[32:].sum(), "trace",ev.sum())
# Modest variance floor for pixels absent from the small calibration sample.
diag = .9*np.diag(S)+.1*np.diag(P)+1e-5
B = np.diag(diag)
metrics = {
    "diagonal": np.outer(mean,mean)+B,
    "empirical": np.outer(mean,mean)+.5*S+.5*B,
    "decoder_gram": np.outer(mean,mean)+.5*G2+.5*B,
    "decoder_kernel": np.outer(mean,mean)+.75*P+.25*B,
    "hybrid": np.outer(mean,mean)+.25*S+.5*P+.25*B,
}
np.savez("/work/input_metrics.npz", **metrics, centered_cal=S, decoder_proxy=P, variance_floor=B)
for name,mat in metrics.items():
    ev=np.linalg.eigvalsh(mat)
    print(name, "min/max eig",ev[0],ev[-1])
