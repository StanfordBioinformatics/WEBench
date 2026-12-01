# WHY: Analyze saved EXECUTE results, estimate covariance shrinkage from input
# statistics, and prepare diagnostic inputs. This does not evaluate any network.
import numpy as np
import json
from pathlib import Path

mapping = {
    "source": [1,14,15,16],
    "c04_cross15": [6,17,18,19],
    "c05_cross3_15": [7,20,21,22],
    "c07_cross35": [9,23,24,25],
    "c09_crossraw": [11,26,27,28],
    "c10_cross05": [12,29,30,31],
}
def read(name, field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field]
                           for p in mapping[name]])
X = np.load("/work/calibration.npy")
T, TD = read("source", "outputs"), read("source", "decoded")
rt = np.sum((X-TD)**2, axis=1)
print("64-image calibration summary; decoded loss is at the mean, not stochastic.")
print("name                    meanK   upper_meanK   p95K    maxK   dec_diff% upper_dec%")
for name in list(mapping)[1:]:
    S, SD = read(name, "outputs"), read(name, "decoded")
    dl = S[:,8:]-T[:,8:]
    k = np.sum(np.expm1(-dl)+dl+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    dr = np.sum((X-SD)**2,axis=1)-rt
    print(f"{name:22s} {k.mean():.6f} {k.mean()+1.96*k.std(ddof=1)/8:.6f}"
          f" {np.quantile(k,.95):.6f} {k.max():.6f}"
          f" {100*dr.mean()/rt.mean():9.4f}"
          f" {100*(dr.mean()+1.96*dr.std(ddof=1)/8)/rt.mean():9.4f}")
Path("/work/cal_pass_map.json").write_text(json.dumps(mapping))

Y = X-X.mean(0)
C = Y.T@Y/len(Y)
fourth = np.mean((Y[:,:,None]*Y[:,None,:]-C)**2,axis=0)/len(Y)
off = ~np.eye(64,dtype=bool)
shrink_est = np.clip(fourth[off].sum()/np.square(C[off]).sum(),0,1)
print("Input-only estimated diagonal-covariance shrinkage:", shrink_est)

imgs = X.reshape(-1,8,8)
for batch, axis in [(0,2),(1,1)]:
    base = imgs[batch*16:(batch+1)*16].copy()
    altered = []
    for i, image in enumerate(base):
        direction = 1 if i%2==0 else -1
        shifted = np.roll(image,direction,axis=axis-1)
        if axis == 2:
            shifted[:,0 if direction==1 else -1] = 0
        else:
            shifted[0 if direction==1 else -1,:] = 0
        z = np.clip(np.rint(16*(0.75*image+0.25*shifted))/16,0,1)
        z[:,0] = 0
        altered.append(z)
    np.save(f"/work/stress{batch}.npy",np.array(altered).reshape(16,64))
rng = np.random.default_rng(20260722)
base = imgs[32:48].copy()
noise = rng.normal(0,0.10,base.shape)*(base>0)
altered = np.clip(np.rint(16*(base+noise))/16,0,1)
np.save("/work/stress2.npy",altered.reshape(16,64))
print("Saved horizontal, vertical, and pixel-noise stress batches (16 images each).")
