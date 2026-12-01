# WHY: Estimate a scalar distribution-shape parameter solely from the supplied BN mean equations.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize_scalar
D=np.load('/work/source_weights.npz')
V=D['conv6_w'].astype(float)[...,0]
mask=(8-np.abs(np.arange(7)-3))/8
M=np.einsum('ick,k->ic',V,mask)
target=D['bn6_mean']-D['conv6_b']
gamma=D['bn5_gamma'].astype(float)
beta=D['bn5_beta'].astype(float)
def means(v):
    scales=np.array([1-v,1+v])/np.sqrt(1+v*v)
    sg=scales[:,None]*gamma[None,:]
    t=beta[None,:]/sg
    mu=np.mean(sg*np.exp(-t*t/2)/np.sqrt(2*np.pi)+beta[None,:]*ndtr(t),axis=0)
    return scales,mu
def loss(v):
    _,mu=means(v)
    return np.mean((M@mu-target)**2)
res=minimize_scalar(loss,bounds=(0.,.85),method='bounded')
scales,mu=means(res.x)
print('shape parameter',res.x,'normalized scales',scales)
print('BN mean-equation RMSE Gaussian/mixture',np.sqrt(loss(0)),np.sqrt(res.fun))
np.savez('/work/scale_mixture.npz',shape=res.x,scales=scales,weights=np.array([.5,.5]))
