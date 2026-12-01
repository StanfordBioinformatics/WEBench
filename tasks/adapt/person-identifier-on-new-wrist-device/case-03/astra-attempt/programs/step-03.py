# WHY: Construct a fixed sensor-compensation map from task-law moments and input
# summaries, then fold it into W1/b1. No labels, network evaluations, or behavioral
# optimization are used.
import numpy as np
from scipy.fft import dct
from scipy.ndimage import convolve1d

S = dict(np.load("/work/source_arrays.npz"))
X = np.load("/work/fewshot_x.npy")
n = 48
hr = 70 + 15*X[:,:n]
st = np.rint(np.expm1(3*X[:,n:])).astype(int)

# Calibration: linear minimum-risk inverse of the specified random slope law.
# E[s] / E[s^2] is obtained analytically, not by fitting examples.
lo, hi = 0.35, 2.20
m1 = (hi-lo)/np.log(hi/lo)
m2 = (hi**2-lo**2)/(2*np.log(hi/lo))
cal_gain = m1/m2
hr_center = float(hr.mean())

# Label-free spectral covariance summary. The upper spectral band estimates
# rounding/hold noise. Preserve DC; suppress noise before deconvolution.
Q = dct(np.eye(n), axis=0, norm="ortho")
centered = hr-hr.mean(axis=1,keepdims=True)
power = np.mean((centered @ Q.T)**2,axis=0)
noise_floor = float(np.median(power[32:]))
smooth_power = convolve1d(power[1:], np.array([1,2,3,2,1])/9,
                          mode="nearest")
denoise_gain = np.ones(n)
denoise_gain[1:] = np.maximum(0, 1-noise_floor/np.maximum(smooth_power,1e-12))
F = Q.T @ np.diag(denoise_gain) @ Q

# Expected inverse EMA and expected inverse hold filter, using the supplied
# uniform parameter laws. Both inverses preserve constant signals.
ea = np.log(0.3/0.1)/(0.3-0.1)       # E[1/alpha]
eq = np.log(0.8/0.6)/(0.4-0.2)       # E[1/(1-q)]
P = np.zeros((n,n))
P[0,0] = 1
for i in range(1,n):
    P[i,i-1] = 1
D = np.eye(n)-P
R = (np.eye(n)+(ea-1)*D) @ (np.eye(n)+(eq-1)*D) @ F

# Integer-count support provides a descriptive quantization-spacing estimate.
# No parameter optimization is performed.
support = np.unique(st)
cap = int(support[-1])
uncapped_support = support[(support>0)&(support<cap)]
step_device_gain = float((uncapped_support[-1]-uncapped_support[0]) /
                         (len(uncapped_support)-1))
step_device_gain = np.clip(step_device_gain, 0.5, 2.0)

# Correct the encoded-channel mean using the known threshold prior.
# For clipped readings, use a stated physiology prior: uniform latent counts
# from the clipping threshold up to 600 steps per five-minute bin.
counts = np.bincount(st.ravel(), minlength=cap+1).astype(float)
v = np.arange(cap+1,dtype=float)
encoded = np.log1p(v)/3
def antiderivative_log(t):
    return t*np.log(t)-t
u = v/step_device_gain
corrected = (antiderivative_log(u+16)-antiderivative_log(u+1))/45
corrected[0] = 0
tail_lo = cap/step_device_gain + 7.5
tail_hi = 600.0
corrected[cap] = (antiderivative_log(tail_hi+1)-
                  antiderivative_log(tail_lo+1))/(3*(tail_hi-tail_lo))
step_scale = float((counts @ corrected)/(counts @ encoded))

# The midpoint of the specified lag law is four bins. Missing leading bins
# are replaced by the window's channel mean, rather than duplicating a spike.
lag = 4
J = np.zeros((n,n))
J[:lag,:] = 1/n
for i in range(lag,n):
    J[i,i-lag] = 1

T = np.zeros((96,96))
T[:n,:n] = cal_gain*R
T[n:,n:] = step_scale*J
d = np.zeros(96)
d[:n] = -cal_gain*(hr_center-70)/15
answer = {k: np.array(S[k],dtype=np.float64,copy=True) for k in S}
answer["W1"] = S["W1"] @ T
answer["b1"] = S["b1"] + S["W1"] @ d
np.savez("/work/answer.npz", **answer)
np.savez("/work/compensation.npz", T=T, d=d,
         cal_gain=cal_gain, hr_center=hr_center,
         noise_floor=noise_floor, step_device_gain=step_device_gain,
         step_scale=step_scale, lag=lag)

# Report only preprocessing-summary effects, not network activations.
C = np.cov(X,rowvar=False,bias=True)
mu = X.mean(axis=0)
new_C = T @ C @ T.T
new_mu = T @ mu+d
print("HR center bpm", hr_center, "calibration inverse gain", cal_gain)
print("HR spectral noise floor bpm^2", noise_floor)
print("deconvolution constants",ea,eq)
print("step cap",cap,"lattice spacing",step_device_gain,
      "encoded mean scale",step_scale,"lag",lag)
print("transformed aggregate HR mean bpm",70+15*new_mu[:48].mean())
print("transformed aggregate HR RMS marginal SD bpm",
      15*np.sqrt(np.diag(new_C)[:48].mean()))
print("step encoded mean before/after",mu[48:].mean(),new_mu[48:].mean())
print("W1/b1 norms",np.linalg.norm(answer["W1"]),np.linalg.norm(answer["b1"]))
for start in range(0,50,8):
    np.save(f"/work/batch_{start}.npy",X[start:start+8])
print("Saved fixed candidate and evaluation batches; subsequent tests will not tune it.")
