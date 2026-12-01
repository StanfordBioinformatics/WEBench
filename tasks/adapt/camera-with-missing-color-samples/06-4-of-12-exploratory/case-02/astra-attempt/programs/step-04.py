# WHY: Compute distribution-level moment formulas from weights and covariance,
# not activations for any particular input. Quantify the fixed mean shift
# caused by discarded filter energy.
import numpy as np
from scipy.special import ndtr
Z=np.load("/work/source_weights.npz")
P=np.load("/work/projection.npz")
F=Z["conv1_w"].reshape(96,12)
S=P["covariance"]
E=P["residual_covariance"]
mu=np.repeat(P["mu"],4)
scale=Z["bn1_g"]/np.sqrt(Z["bn1_var"]+1e-5)
mean=scale*(F@mu-Z["bn1_mean"])+Z["bn1_b"]
v0=np.einsum("oi,ij,oj->o",F,S,F)*scale**2
v1=np.einsum("oi,ij,oj->o",F,S-E,F)*scale**2
def positive_normal_mean(mean,var):
    sd=np.sqrt(var)
    t=mean/sd
    return sd*np.exp(-t*t/2)/np.sqrt(2*np.pi)+mean*ndtr(t)
m0=positive_normal_mean(mean,v0)
m1=positive_normal_mean(mean,v1)
delta=m0-m1

# Exact average validity factors for conv2's padding on a 32x32 feature grid.
valid_y=np.array([np.mean((2*np.arange(16)+dy>=0)&
                          (2*np.arange(16)+dy<32)) for dy in range(-2,3)])
valid_x=np.array([np.mean((2*np.arange(16)+dx>=0)&
                          (2*np.arange(16)+dx<32)) for dx in range(-1,2)])
K=np.einsum("oihw,h,w->oi",Z["conv2_w"],valid_y,valid_x)
shift=K@delta
old_pred=K@m0
actual=Z["bn2_mean"]
print("Analytic original mean versus stored bn2_mean:")
print("relative residual",np.linalg.norm(old_pred-actual)/np.linalg.norm(actual))
print("cosine",old_pred@actual/(np.linalg.norm(old_pred)*np.linalg.norm(actual)))
print("norm ratio",np.linalg.norm(old_pred)/np.linalg.norm(actual))
print("Per-channel positive-mean deficit:",np.percentile(delta,[0,25,50,75,100]))
print("Induced shift in BN2 standardized units:",
      np.percentile(shift/np.sqrt(Z["bn2_var"]+1e-5),[0,10,25,50,75,90,100]))
np.savez("/work/mean_correction.npz",delta=delta,shift=shift,
         original_marginal_mean=m0,projected_marginal_mean=m1,K=K)
