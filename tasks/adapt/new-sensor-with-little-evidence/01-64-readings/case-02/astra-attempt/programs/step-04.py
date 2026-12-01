# WHY: Encode the posterior-averaged affine inverse sensor transformation
# exactly in the normalization tensors, without evaluating the network.
import numpy as np

D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
samples = np.load("/work/sensor_posterior_samples.npy")
pairs = D["planes"].astype(int)
m = M["mean"]

def averaged_inverse(rows, prior_gain=False):
    lw = rows[:,-1].copy()
    if prior_gain:
        # Sensitivity check: uniform gains instead of uniform log-gains.
        lw += rows[:,6:12].sum(axis=1)
    w = np.exp(lw-lw.max())
    w /= w.sum()
    H = np.zeros((12,12))
    for b,(i,j) in enumerate(pairs):
        ic = w@(np.exp(-rows[:,6+b])*np.cos(rows[:,b]))
        is_ = w@(np.exp(-rows[:,6+b])*np.sin(rows[:,b]))
        H[np.ix_([i,j],[i,j])] = [[ic,is_],[-is_,ic]]
    delta_mean = w@rows[:,12:24]
    new_mu = m+np.linalg.solve(H,delta_mean)
    return H,new_mu,delta_mean

H,new_mu,delta_mean = averaged_inverse(samples)
new_P = D["P"]@H
out = {k: np.array(D[k],dtype=np.float64,copy=True)
       for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"] = np.asarray(new_mu,dtype=np.float64)
out["P"] = np.asarray(new_P,dtype=np.float64)
for k,a in out.items():
    assert a.dtype == np.float64
    assert np.isfinite(a).all() and np.abs(a).max() <= 1e6
for k in ["W1","b1","W2","b2","W3","b3"]:
    assert np.array_equal(out[k],D[k])
np.savez("/work/answer.npz",**out)

Ahat = np.linalg.inv(H)
beta_hat = new_mu-Ahat@D["mu"]
angles,gains = [],[]
for i,j in pairs:
    angles.append(np.arctan2(Ahat[j,i],Ahat[i,i]))
    gains.append(np.hypot(Ahat[i,i],Ahat[j,i]))

# Check the affine coefficient identity, not network outputs on inputs.
matrix_error = np.max(np.abs(new_P@Ahat-D["P"]))
constant_error = np.max(np.abs(
    new_P@new_mu - D["P"]@(H@m+delta_mean)))

parts = [averaged_inverse(s) for s in np.array_split(samples,4)]
Hg,mug,_ = averaged_inverse(samples,prior_gain=True)
np.savez("/work/calibration_summary.npz", A=Ahat,beta=beta_hat,
         inverse=H,source_mean_error=delta_mean)

np.set_printoptions(precision=7,suppress=True)
print("Effective sensor angles, degrees:",np.rad2deg(angles))
print("Effective sensor gains:",np.array(gains))
print("Effective offsets:",beta_hat)
print("Submitted mu:",new_mu)
print("Affine matrix/constant identity residuals:",
      matrix_error,constant_error)
print("Largest quarter-sample variation in inverse coefficients:",
      max(np.max(np.abs(h-H)) for h,_,_ in parts))
print("Largest quarter-sample variation in adapted mean:",
      max(np.max(np.abs(q-new_mu)) for _,q,_ in parts))
print("Uniform-gain prior sensitivity, max inverse/mean changes:",
      np.max(np.abs(Hg-H)),np.max(np.abs(mug-new_mu)))
print("All effective sensor parameters within stated bounds:",
      np.all(np.abs(angles)<=4*np.pi/9) and
      np.all(np.abs(np.log(gains))<=.4) and
      np.all(np.abs(beta_hat)<=1.5))
print("Saved /work/answer.npz; classifier layers unchanged.")
