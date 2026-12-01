# WHY: Derive input moments from stored weight/BN arrays using linear moment equations.
# No network is evaluated on any input.
import numpy as np
Z = np.load("/work/source_arrays.npz")
C = Z["conv1_w"].reshape(96,12)
v = Z["bn1_var"]
m = Z["bn1_mean"]
H = 0.5*np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]], dtype=float)
T = np.kron(np.eye(3), H)
F = (C @ T.T).reshape(96,3,4)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
B = np.stack([(1 if i==j else 2)*F[:,i,k]*F[:,j,k]
              for k in range(4) for i,j in pairs], axis=1)
mu_rgb, *_ = np.linalg.lstsq(C.reshape(96,3,4).sum(axis=2), m, rcond=None)
print("Estimated standardized RGB mean:", mu_rgb)
print("BN mean equation RMS residual:",
      np.sqrt(np.mean((C @ np.repeat(mu_rgb,4)-m)**2)))
solutions = {}
for label, scale in [("absolute", np.ones(96)), ("relative", 1/v),
                      ("mixed", 1/np.sqrt(v))]:
    theta, *_ = np.linalg.lstsq(B*scale[:,None], v*scale, rcond=None)
    S = np.zeros((4,3,3))
    for k in range(4):
        for q,(i,j) in enumerate(pairs):
            S[k,i,j] = S[k,j,i] = theta[k*6+q]
    pred = B@theta
    print("\n",label,"condition:", np.linalg.cond(B*scale[:,None]))
    print("covariances for DC, horizontal, vertical, diagonal modes:\n", S)
    print("mode eigenvalues:", np.linalg.eigvalsh(S))
    print("variance-equation relative RMS:",
          np.sqrt(np.mean(((pred-v)/v)**2)))
    print("variance-equation absolute RMS:", np.sqrt(np.mean((pred-v)**2)))
    solutions[label] = S
print("\nCamera null directions:")
for a,b in [(0,0),(0,1),(1,1)]:
    _,_,vt = np.linalg.svd(Z["cam_resp"][a,b])
    print((a,b), vt[-1])
np.savez("/work/moment_analysis.npz", H=H, T=T, mu_rgb=mu_rgb, **solutions)
