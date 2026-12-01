# WHY: Infer a fixed positive-semidefinite kernel metric from folded-weight offset equations; no images or network evaluations are used.
import numpy as np, sys
from scipy.optimize import nnls, brentq
from scipy.special import ndtr
sys.path.insert(0,'/work')
from weight_design import coords, spatial_cov, relu_mean
W=np.load('/work/source_weights.npz');O=np.load('/work/offset_estimates.npz');D=np.load('/work/padding_operators.npz')
mu=O['t1_conv1_reference_offset'];m=O['t1_conv2_reference_offset']
beta=D['t1_conv1_DC']@mu+W['t1_conv1_b']
target_sigma=[]
for a,b in zip(beta,m):
    if b<=max(a,0)+1e-9:
        target_sigma.append(.02)
    else:
        target_sigma.append(brentq(lambda s:float(relu_mean(a,s))-b,1e-6,10))
target_sigma=np.array(target_sigma)
color=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
color/=np.linalg.norm(color,axis=1,keepdims=True)
lengths=np.array([.4,.8,1.6,3.2,6.4,1e6])
def basis_for(a):
    positions=coords(a.shape[2],a.shape[3]);flat=a.reshape(len(a),-1)
    cols=[]
    for v in color:
        for length in lengths:
            C=np.kron(np.outer(v,v),spatial_cov(positions,positions,length))
            cols.append(np.einsum('ic,cd,id->i',flat,C,flat))
    return np.array(cols).T
A=basis_for(W['t1_conv1_w'])
v=target_sigma**2
# Relative coefficient-norm fitting, with a small ridge on the PSD basis weights.
scale=np.maximum(v,.05)
ridge=.035
q=nnls(np.vstack([A/scale[:,None],ridge*np.eye(18)]),
       np.r_[v/scale,np.zeros(18)],maxiter=5000)[0]
pred=A@q
print('target standard deviations',np.round(np.quantile(target_sigma,[0,.25,.5,.75,1]),3))
print('norm-system relative RMS',np.sqrt(np.mean(((pred-v)/scale)**2)))
print('PSD metric basis coefficients (three color axes x six spatial scales)\n',np.round(q.reshape(3,6),4))
pixelC=sum(q[i*6:(i+1)*6].sum()*np.outer(vv,vv) for i,vv in enumerate(color))
print('pixel covariance metric\n',np.round(pixelC,4))
sig2=np.sqrt(basis_for(W['t2_b1_w'])@q)
ratio=O['t2_b2_reference_offset']/sig2
print('T2 inferred pooled-offset / first-filter metric norm',np.round(np.quantile(ratio,[0,.25,.5,.75,1]),3))
np.savez('/work/pixel_metric.npz',q=q,color=color,lengths=lengths,
         t1_sigma=target_sigma,t2_sigma=sig2)
