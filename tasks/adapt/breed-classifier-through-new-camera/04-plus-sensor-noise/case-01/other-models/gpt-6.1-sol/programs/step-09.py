# WHY: Examine consistency of the analytic normalization prior with adjacent folded weight and bias tensors.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/source_arrays.npz')
F=np.load('/work/final_design_diagnostics.npz')
w1=D['conv1_w'].reshape(32,45)
mu=F['mu']
pmask=F['pmask']
b1=D['conv1_b']+w1@(np.repeat(mu,15)*np.tile(pmask,3))
V=w1@F['Ctarget']@w1.T
sd=np.sqrt(np.diag(V))
m1=sd*np.exp(-.5*(b1/sd)**2)/np.sqrt(2*np.pi)+b1*ndtr(b1/sd)
centers=2*np.arange(16)
ym=((centers[:,None]+np.arange(-2,3)>=0)&(centers[:,None]+np.arange(-2,3)<32)).mean(0)
xm=((centers[:,None]+np.arange(-1,2)>=0)&(centers[:,None]+np.arange(-1,2)<32)).mean(0)
S2=np.einsum('oiyx,y,x->oi',D['conv2_w'],ym,xm)
u,s,vt=np.linalg.svd(S2,full_matrices=False)
unreg=np.linalg.lstsq(S2,-D['conv2_b'],rcond=None)[0]
res=D['conv2_b']+S2@m1
print("Second-layer DC singular values:",np.round(s,3))
print("Predicted first-layer rectified means:",np.round(m1,3))
print("Bias-implied unregularized means:",np.round(unreg,3))
print("Folded-bias consistency RMS with prior:",np.sqrt(np.mean(res**2)))
print("LS residual RMS:",np.sqrt(np.mean((D['conv2_b']+S2@unreg)**2)))
print("Mean estimates RMS difference:",np.sqrt(np.mean((m1-unreg)**2)))
np.savez('/work/bias_consistency.npz',S2=S2,m1=m1,beta1=b1,unreg=unreg,residual=res)
