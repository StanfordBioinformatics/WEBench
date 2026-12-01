# WHY: Recover stationary patch-moment estimates from supplied weight tensors only.
# No images, network outputs, or hidden activations are computed.
import numpy as np
S = np.load("/work/source_weights.npz")
w = S["conv1_w"].reshape(96,3,4)
H = np.array([[1,1,1,1],[1,-1,1,-1],
              [1,1,-1,-1],[1,-1,-1,1]], dtype=float)/2
wh = np.einsum("ocs,ms->ocm", w, H)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
B = []
for m in range(4):
    for i,j in pairs:
        B.append(wh[:,i,m]*wh[:,j,m]*(1 if i==j else 2))
B = np.array(B).T
v = S["bn1_var"]
for mode in ("absolute","relative"):
    scale = np.ones(96) if mode=="absolute" else 1/np.maximum(v,0.02)
    theta = np.linalg.lstsq(B*scale[:,None],v*scale,rcond=None)[0]
    C = np.zeros((4,3,3))
    for m in range(4):
        for n,(i,j) in enumerate(pairs):
            C[m,i,j] = C[m,j,i] = theta[m*6+n]
    pred = B@theta
    print("\n",mode,"design condition", np.linalg.cond(B*scale[:,None]))
    print("Relative residual RMS",np.sqrt(np.mean(((pred-v)/np.maximum(v,.02))**2)))
    for m in range(4):
        print("Spatial mode",m,"covariance\n",C[m],"eigenvalues",np.linalg.eigvalsh(C[m]))
    np.save("/work/cov_"+mode+".npy",C)
mu = np.linalg.lstsq(w.sum(axis=2),S["bn1_mean"],rcond=None)[0]
print("\nRecovered standardized RGB mean:",mu)
print("Mean equation RMS:", np.sqrt(np.mean((w.sum(axis=2)@mu-S["bn1_mean"])**2)))
print("First-layer squared weight norm by spatial mode:",np.sum(wh**2,axis=(0,1)))
print("BN-normalized squared norm by spatial mode:",
      np.sum((wh*S["bn1_g"][:,None,None]/np.sqrt(v[:,None,None]+1e-5))**2,axis=(0,1)))
np.save("/work/estimated_mean.npy",mu)
np.save("/work/moment_design.npy",B)
