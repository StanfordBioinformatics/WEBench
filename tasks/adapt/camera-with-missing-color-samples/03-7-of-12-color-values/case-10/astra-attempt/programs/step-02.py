# WHY: Algebraically invert equations among supplied weights and BN buffers;
# no images, network outputs, or evaluated activations are used.
import numpy as np
Z = np.load("/work/source_arrays.npz")
F = Z["conv1_w"].reshape(96,12)
m = Z["bn1_mean"]
v = Z["bn1_var"]
S = np.repeat(np.eye(3), 4, axis=0)
mu_full = np.linalg.lstsq(F, m, rcond=None)[0]
mu_color = np.linalg.lstsq(F @ S, m, rcond=None)[0]
print("Mean, unrestricted C,H,W:\n", mu_full.reshape(3,2,2))
print("Mean, spatially shared:", mu_color)
print("Mean equation relative residuals:",
      np.linalg.norm(F@mu_full-m)/np.linalg.norm(m),
      np.linalg.norm(F@S@mu_color-m)/np.linalg.norm(m))

# General symmetric covariance.
pairs = [(i,j) for i in range(12) for j in range(i,12)]
B = np.zeros((len(pairs),12,12))
for k,(i,j) in enumerate(pairs):
    B[k,i,j] = 1
    B[k,j,i] = 1
Q = np.einsum("oi,kij,oj->ok", F, B, F)
results = {}
for label,scale in [("full_absolute",np.ones(96)),
                    ("full_relative",1/np.maximum(v,0.02))]:
    coef = np.linalg.lstsq(Q*scale[:,None],v*scale,rcond=None)[0]
    cov = np.einsum("k,kij->ij",coef,B)
    print(label, "eigenvalues:",np.linalg.eigvalsh(cov))
    print("  relative RMS equation residual:",np.sqrt(np.mean(((np.diag(F@cov@F.T)-v)/v)**2)))
    print("  diagonal:\n",np.diag(cov).reshape(3,2,2))
    results[label] = cov

# Spatially stationary, reflection-symmetric covariance:
# each displacement class has its own symmetric 3x3 color covariance.
Bs = []
for displacement in [(0,0),(0,1),(1,0),(1,1)]:
    for c in range(3):
        for d in range(c,3):
            T = np.zeros((12,12))
            for i in range(12):
                ci,si = divmod(i,4)
                ai,bi = divmod(si,2)
                for j in range(12):
                    cj,sj = divmod(j,4)
                    aj,bj = divmod(sj,2)
                    if (abs(ai-aj),abs(bi-bj)) == displacement and sorted((ci,cj)) == [c,d]:
                        T[i,j] = 1
            Bs.append(T)
Bs = np.array(Bs)
Qs = np.einsum("oi,kij,oj->ok",F,Bs,F)
for label,scale in [("stationary_absolute",np.ones(96)),
                    ("stationary_relative",1/np.maximum(v,0.02))]:
    coef = np.linalg.lstsq(Qs*scale[:,None],v*scale,rcond=None)[0]
    cov = np.einsum("k,kij->ij",coef,Bs)
    print(label,"eigenvalues:",np.linalg.eigvalsh(cov))
    print("  relative RMS equation residual:",np.sqrt(np.mean(((np.diag(F@cov@F.T)-v)/v)**2)))
    print("  same-site color covariance:\n",cov[np.ix_([0,4,8],[0,4,8])])
    print("  same-color spatial covariance (red):\n",cov[:4,:4])
    results[label] = cov
results["mu_full"] = mu_full
results["mu_shared"] = S @ mu_color
np.savez("/work/patch_statistics.npz", **results)
