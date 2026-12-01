# WHY: Construct a camera-adapted network by an analytic conditional linear
# projection using recovered input moments. All later layers are unchanged.
import numpy as np
from scipy.special import ndtr

D = np.load("/work/source_arrays.npz")
Q = np.load("/work/full_moments.npz")
names = [k for k in D.files if k != "cam_resp"]
N = {k: D[k].astype(np.float64).copy() for k in names}
K = D["conv1_w"].reshape(96,12)
M,L,mu = Q["M"],Q["L"],Q["mu"]

# Active camera standardized coordinates obey z = M*x + d.
d = 2*(M.sum(axis=1)-1)
offset = mu - L@(M@mu+d)
Knew = np.zeros((96,12))
Knew[:,:4] = K@L
N["conv1_w"] = Knew.reshape(96,3,2,2)
N["bn1_mean"] = D["bn1_mean"] - K@offset
np.savez("/work/cell_lmmse.npz",**N)
np.savez("/work/answer.npz",**N)

print("conv1 coefficient range:",N["conv1_w"].min(),N["conv1_w"].max())
print("new BN1 mean range:",N["bn1_mean"].min(),N["bn1_mean"].max())
print("BN1 biases quantiles:",np.percentile(D["bn1_b"],[0,10,25,50,75,90,100]))
s0=np.abs(D["bn1_g"])*np.sqrt(Q["v0"]/(D["bn1_var"]+1e-5))
sp=np.abs(D["bn1_g"])*np.sqrt(Q["vp"]/(D["bn1_var"]+1e-5))
b=D["bn1_b"]
def rect_mean(m,s):
    t=m/s
    return s*np.exp(-.5*t*t)/np.sqrt(2*np.pi)+m*ndtr(t)
r0=rect_mean(b,s0)
rp=rect_mean(b,sp)
print("Gaussian rectified mean loss quantiles (analytic, not a network run):",
      np.percentile(r0-rp,[0,10,25,50,75,90,100]))
# Summarize the induced aggregate conv2 offset, using tensor contractions only.
delta=np.einsum("oihw,i->o",D["conv2_w"],rp-r0)
print("Analytic conv2 offset in BN2 standard-deviation units:",
      np.percentile(delta/np.sqrt(D["bn2_var"]+1e-5),[0,10,25,50,75,90,100]))
print("files saved: cell_lmmse.npz, answer.npz")
