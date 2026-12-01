# WHY: Evaluate an analytic rectifier-mean correction using weight-derived Gaussian moments.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/decoder.npz")
r=D["retained"]
v=np.asarray(W["bn1_var"])
g=np.asarray(W["bn1_g"])
b=np.asarray(W["bn1_b"])
s=np.abs(g)*np.sqrt(v/(v+1e-5))
sp=s*np.sqrt(np.maximum(r,0))
def positive_normal_mean(m,sd):
    t=m/sd
    return sd*np.exp(-.5*t*t)/np.sqrt(2*np.pi)+m*ndtr(t)
old_m=positive_normal_mean(b,s)
new_m=positive_normal_mean(b,sp)
delta=old_m-new_m
K2=np.asarray(W["conv2_w"])
# Fractions of conv2 output locations where each kernel offset is in bounds.
vh=np.array([15,15,16,16,15])/16
vw=np.array([15,16,16])/16
valid=vh[:,None]*vw[None,:]
B=np.einsum("oihw,hw->oi",K2,valid)
old_pred=B@old_m
shift=B@delta
sd2=np.sqrt(np.asarray(W["bn2_var"])+1e-5)
print("rectifier mean correction quantiles:",np.quantile(delta,[0,.1,.25,.5,.75,.9,1]))
print("BN2 mean correction / source std quantiles:",np.quantile(shift/sd2,[0,.1,.25,.5,.75,.9,1]))
print("Source BN2 mean vs Gaussian prediction:")
print("RMS stored mean:",np.sqrt(np.mean(np.asarray(W["bn2_mean"])**2)))
print("RMS predicted mean:",np.sqrt(np.mean(old_pred**2)))
print("RMS difference in BN2 std units:",np.sqrt(np.mean(((old_pred-W["bn2_mean"])/sd2)**2)))
print("correlation:",np.corrcoef(old_pred,W["bn2_mean"])[0,1])
# A predetermined analytic candidate: restore the expected missing first-layer
# rectifier contribution through BN2's offset, averaged over padding locations.
base=dict(np.load("/work/cell_lmmse.npz"))
base["bn2_mean"]=np.asarray(W["bn2_mean"])-shift
np.savez("/work/cell_moment_corrected.npz",**base)
np.savez("/work/rectifier_moments.npz",source_mean=old_m,projected_mean=new_m,delta=delta,shift=shift)
print("Saved /work/cell_moment_corrected.npz")
