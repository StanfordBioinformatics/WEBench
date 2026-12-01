# WHY: Algebraically inspect local covariance implied by the supplied conv1 and BN1 arrays.
# This uses only model arrays, not images, activations, EXECUTE results, or behavioral targets.
import numpy as np
Z = np.load("/work/source_arrays.npz")
F = Z["conv1_w"].reshape(96,12)
v = Z["bn1_var"]
m = Z["bn1_mean"]
H = np.array([[1,1,1,1],[1,-1,1,-1],
              [1,1,-1,-1],[1,-1,-1,1]],dtype=float).T/2
U = np.einsum("ocs,st->oct", F.reshape(96,3,4), H)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
D = np.column_stack([U[:,i,t]*U[:,j,t]*(1 if i==j else 2)
                     for t in range(4) for i,j in pairs])
np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("Spatial mode order: DC, horizontal, vertical, diagonal")
print("Covariance equation condition:", np.linalg.cond(D))
for label,scale in [
    ("unweighted", np.ones(96)),
    ("relative", 1/np.maximum(v,0.01)),
    ("intermediate", 1/np.sqrt(np.maximum(v,0.01)))
]:
    theta = np.linalg.lstsq(D*scale[:,None], v*scale, rcond=None)[0]
    S = np.zeros((4,3,3))
    for t in range(4):
        for n,(i,j) in enumerate(pairs):
            S[t,i,j]=S[t,j,i]=theta[6*t+n]
    pred = D@theta
    print("\n",label, "absolute RMS",np.sqrt(np.mean((pred-v)**2)),
          "relative RMS", np.sqrt(np.mean(((pred-v)/v)**2)))
    for t in range(4):
        print("Mode",t,"\n",S[t],"\neigenvalues",np.linalg.eigvalsh(S[t]))
    np.savez(f"/work/cov_{label}.npz", modal=S, H=H)
M = F.reshape(96,3,4).sum(axis=2)
mu = np.linalg.lstsq(M,m,rcond=None)[0]
mu_full = np.linalg.lstsq(F,m,rcond=None)[0].reshape(3,2,2)
print("\nStationary standardized RGB mean:", mu)
print("Stationary mean residual RMS:",np.sqrt(np.mean((M@mu-m)**2)))
print("Unrestricted mean:\n",mu_full)
print("Unrestricted mean residual RMS:",np.sqrt(np.mean((F@mu_full.ravel()-m)**2)))
np.save("/work/input_mean.npy", mu)
