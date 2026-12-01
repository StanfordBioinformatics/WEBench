# WHY: Fit a positive quadratic metric to folded-weight scale proxies, not to examples, outputs, or activations.
import numpy as np
from scipy.optimize import nnls
w=np.asarray(W["conv1_w"])
wa=np.load("/work/weight_analysis.npz")
mean_offset=wa["bias_alignment"][1:]
beta=np.asarray(W["conv1_b"])+w.sum(axis=(2,3))@mean_offset
offset=wa["offset_proxy"]
# A scale proxy derived solely from folded biases and weight sums.
t=2*np.pi*np.maximum(offset-0.5*beta,0.08)**2
coords=np.array([(y,x) for y in range(3) for x in range(5)])
d2=np.sum((coords[:,None]-coords[None,:])**2,axis=2)
a=w.reshape(32,45)
scales=[.5,1.,2.,4.,8.,16.,np.inf]
colors=[np.ones((3,3)),np.eye(3)-np.ones((3,3))/3]
bases=[]
labels=[]
for ci,col in enumerate(colors):
    for s in scales:
        spatial=np.ones((15,15)) if np.isinf(s) else np.exp(-d2/(2*s*s))
        bases.append(np.kron(col,spatial))
        labels.append((ci,s))
Q=np.array([np.einsum("oi,ij,oj->o",a,C,a) for C in bases]).T
coef=nnls(Q/t[:,None],np.ones(32))[0]
pred=Q@coef
print("Positive metric coefficients (0=luminance, 1=colour differences):")
for lab,x in zip(labels,coef):
    print(lab,round(x,6))
print("Metric diagonal:",np.diag(sum(c*C for c,C in zip(coef,bases)))[:3])
print("Relative norm-proxy residual RMS:",np.sqrt(np.mean((pred/t-1)**2)))
print("filter, offset proxy, centred-bias proxy, norm target, fitted norm:")
for i in range(32):
    print(i,*np.round([offset[i],beta[i],np.sqrt(t[i]),np.sqrt(pred[i])],4))
np.savez("/work/metric_analysis.npz",coef=coef,scales=np.array(scales),
         norm_target=t,norm_fit=pred,beta_proxy=beta,mean_offset=mean_offset,
         offset_proxy=offset)
