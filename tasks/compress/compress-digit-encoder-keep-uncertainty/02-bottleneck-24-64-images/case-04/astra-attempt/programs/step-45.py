# WHY: Prepare input-only robustness probes; this does not evaluate a network
# or alter any candidate weights.
import numpy as np
X=np.load("/work/cal.npy").reshape(-1,8,8)
Y=X[:48].copy()
for i in range(16):
    shifted=np.zeros((8,8))
    if i%2==0:
        shifted[:,:-1]=X[i,:,1:]
    else:
        shifted[:,1:]=X[i,:,:-1]
    Y[i]=.75*X[i]+.25*shifted
for i in range(16,32):
    shifted=np.zeros((8,8))
    if i%2==0:
        shifted[:-1,:]=X[i,1:,:]
    else:
        shifted[1:,:]=X[i,:-1,:]
    Y[i]=.75*X[i]+.25*shifted
rng=np.random.default_rng(314159)
# Only perturb coordinates with nonzero calibration variation.
mask=(np.diag(np.load("/work/stats.npz")["cov"])>0).reshape(8,8)
Y[32:48]=X[32:48]+rng.normal(0,1/16,size=(16,8,8))*mask
Y=np.rint(np.clip(Y,0,1)*16)/16
Y=Y.reshape(48,64)
np.save("/work/probes.npy",Y)
for j in range(3):
    np.save(f"/work/probe16_{j}.npy",Y[16*j:16*j+16])
print("Probe shapes",Y.shape,"mean squared pixel change",
      np.mean(np.sum((Y-X[:48].reshape(48,64))**2,axis=1)))
