# WHY: Analyze normalization statistics algebraically, without evaluating inputs.
# The ReLU identity relu(z)=(z+abs(z))/2 separates mean and contrast contributions.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/source_arrays.npz')
Z=np.load('/work/reconstruction.npz')
F=D['conv1_w'].reshape(96,12)
scale=D['bn1_g']/np.sqrt(D['bn1_var']+1e-5)
beta=D['bn1_b']+scale*(F@Z['mu']-D['bn1_mean'])
sig=np.sqrt(np.einsum('oi,ij,oj->o',F,Z['C'],F))*scale
siglocal=sig*np.sqrt(Z['retained'])
def gaussian_abs(sd,b):
    t=b/sd
    return sd*np.sqrt(2/np.pi)*np.exp(-.5*t*t)+b*(2*ndtr(t)-1)
abs0=gaussian_abs(sig,beta)
abs1=gaussian_abs(siglocal,beta)
ph=np.array([15,15,16,16,15])/16
pw=np.array([15,16,16])/16
M=np.einsum('oihw,h,w->oi',D['conv2_w'],ph,pw)
v=D['bn2_mean']-.5*M@beta
p=.5*M@abs0
tail_factor=np.dot(v,p)/np.dot(p,p)
print("Stored-statistic absolute-moment factor:",tail_factor)
print("Mean relative discrepancy under Gaussian assumption:",
      np.linalg.norm(v-p)/np.linalg.norm(v))
print("Mean relative discrepancy with shared absolute-moment factor:",
      np.linalg.norm(v-tail_factor*p)/np.linalg.norm(v))
delta=.5*tail_factor*(abs0-abs1)
shift=M@delta
print("Estimated lost first-layer mean quantiles:",
      np.quantile(delta,[0,.25,.5,.75,1]))
print("Implied BN2-normalized mean shift quantiles:",
      np.quantile(shift/np.sqrt(D['bn2_var']+1e-5),[0,.1,.25,.5,.75,.9,1]))
print("Mean-shift RMS in BN2 units:",
      np.sqrt(np.mean(shift**2/(D['bn2_var']+1e-5))))
np.savez('/work/mean_design.npz',beta=beta,sig=sig,siglocal=siglocal,
         abs0=abs0,abs1=abs1,tail_factor=tail_factor,delta=delta)
