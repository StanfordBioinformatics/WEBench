# WHY: Compare analytic moment summaries with supplied BN parameter summaries.
# These are weight/covariance calculations, not evaluations on specific inputs.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/source_arrays.npz")
Q=np.load("/work/full_moments.npz")
b=D["bn1_b"]
s=np.abs(D["bn1_g"])*np.sqrt(Q["v0"]/(D["bn1_var"]+1e-5))
r=s*np.exp(-.5*(b/s)**2)/np.sqrt(2*np.pi)+b*ndtr(b/s)
fh=np.array([15,15,16,16,15])/16
fw=np.array([15,16,16])/16
A=np.einsum("oihw,h,w->oi",D["conv2_w"],fh,fw)
mg=A@r
print("Supplied BN2 mean norm:",np.linalg.norm(D["bn2_mean"]))
print("Gaussian-moment BN2 mean norm:",np.linalg.norm(mg))
print("Their cosine:",np.dot(mg,D["bn2_mean"])/(np.linalg.norm(mg)*np.linalg.norm(D["bn2_mean"])))
print("Relative difference:",np.linalg.norm(mg-D["bn2_mean"])/np.linalg.norm(D["bn2_mean"]))
print("Element ratios, where |Gaussian moment|>1:",
      np.percentile((D["bn2_mean"]/mg)[np.abs(mg)>1],[0,10,25,50,75,90,100]))
# Inspect geometry of filters whose input variance is poorly observable.
order=np.argsort(Q["vp"]/Q["v0"])
K=D["conv1_w"].reshape(96,3,4)
scale=D["bn1_g"]/np.sqrt(D["bn1_var"]+1e-5)
print("Lowest-retention first-layer filters (index, retained fraction, RGB DC coefficients):")
for i in order[:16]:
    print(int(i), round(float(Q["vp"][i]/Q["v0"][i]),4),np.round(scale[i]*K[i].sum(axis=1),3))
print("Parameter-only computation complete.")
